"""Local fixed-camera control. All images, devices and joint states are synthetic."""
from pathlib import Path
from queue import SimpleQueue
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from robot_follow.configuration.follow import FollowConfiguration
from robot_follow.configuration.motion import resolve_motion_options
from robot_follow.control import servo
from robot_follow.control.components import ServoComponents
from robot_follow.control.gripper import GripperMapper
from robot_follow.control.planar import PlanarFollower, PlanarSample
from robot_follow.hardware.camera import CameraSession
from robot_follow.hardware import webcam
from robot_follow.runtime.cli import parse_args
from robot_follow.runtime.control import RunControl
from robot_follow.runtime.observation import TargetObservation
from robot_follow.runtime.webcam import detect_sample, publish_sample


ROOT = Path(__file__).resolve().parents[1]


def mapper():
    return GripperMapper(closed_px=10., open_px=100., closed_deg=5., open_deg=285., initial_deg=120.,
                         filter_mode='ema', smoothing=.75, deadband=1., hold_while_moving=False,
                         euro_filter=None, palm_ratio_range=(.18, .90))


def hand(x=.5, y=.5, track=None, gap=.008):
    landmarks = [SimpleNamespace(x=x, y=y) for _ in range(21)]
    world = [SimpleNamespace(x=0., y=0., z=0.) for _ in range(21)]
    world[9].y = .08
    world[8].x = gap
    return PlanarSample((x, y), track if track is not None else object(), 20., landmarks, world)


class CameraTests(unittest.TestCase):
    def test_enumeration_excludes_metadata_ir_and_depth_without_opening(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for i, (name, interface, index) in enumerate((
                    ('Integrated RGB Camera', 'Integrated Camera', '0'),
                    ('Integrated RGB Camera', 'Integrated Camera', '1'),
                    ('Integrated RGB Camera', 'Integrated IR Camera', '0'),
                    ('Intel RealSense D435i', 'RGB', '0'), ('Orbbec Gemini 305', '', '0'))):
                node = root / f'video{i}'
                node.mkdir()
                (node / 'index').write_text(index)
                dev = root / f'usb{i}'
                (dev / 'interface').mkdir(parents=True)
                for k, v in {'product': name, 'idVendor': '1234', 'idProduct': '5678'}.items():
                    (dev / k).write_text(v)
                (dev / 'interface/interface').write_text(interface)
                (node / 'device').symlink_to(dev / 'interface')
            devices = list(webcam._devices(root))
            self.assertEqual(len(devices), 1)
            self.assertEqual(devices[0][1], '/dev/video0')
            self.assertEqual(list(webcam._devices(root)), devices)
            with patch.object(webcam, '_devices', return_value=devices):
                with self.assertRaises(ValueError):
                    webcam._select('/dev/video0')

    def test_capture_mirrors_once_and_releases(self):
        frame = np.zeros((8, 16, 3), np.uint8)
        frame[:, 0, 0] = 7
        capture = Mock()
        capture.read.side_effect = lambda: (not threading.Event().wait(.003), frame)
        info = {'name': 'UVC', 'serial': 'uvc-test'}
        with patch.object(webcam, '_select', return_value=(info, '/dev/video6')), \
                patch('cv2.VideoCapture', return_value=capture):
            session = CameraSession(webcam.WebcamCamera, lambda _: None)
            camera = session.open()
            try:
                color, depth, scale = session.get_frames()
                self.assertIsNone(depth)
                self.assertIsNone(scale)
                self.assertIsNone(session.signature.intrinsics)
                self.assertEqual((camera.width, camera.height), (16, 8))
                np.testing.assert_array_equal(color, frame[:, ::-1])
            finally:
                session.stop()
            capture.release.assert_called_once()

    def test_no_open_or_first_frame_failure(self):
        for opened in (False, True):
            capture = Mock()
            capture.isOpened.return_value = opened
            capture.read.return_value = False, None
            with patch.object(webcam, '_select', return_value=({'name':'UVC', 'serial':'uvc-x'}, '/dev/video6')), \
                    patch('cv2.VideoCapture', return_value=capture), self.assertRaises(RuntimeError):
                webcam.WebcamCamera()
            capture.release.assert_called_once()

    def test_detection_requires_current_unambiguous_knuckles(self):
        sample = hand()
        palm = SimpleNamespace(solo=True, uncontested=True, visual_track=sample.track)
        detector = SimpleNamespace(identity=SimpleNamespace(target=palm), detected_count=1,
                                   detect=lambda *a, **kw:(12, 3, sample.landmarks), world_landmarks=sample.world)
        def detect():
            return detect_sample(detector, np.zeros((30, 40, 3)), 1., lambda *_: (20.,None,None))[0]
        self.assertEqual(detect().xy, sample.xy)
        detector.detected_count = 2
        self.assertIsNone(detect())
        detector.detected_count = 1
        palm.uncontested = False
        self.assertIsNone(detect())
        palm.uncontested = True
        sample.landmarks[4].x = np.nan
        self.assertIsNone(detect().pinch_px)
        sample.landmarks[17].y = np.inf
        self.assertIsNone(detect())

    def test_webcam_limits_and_explicit_selection(self):
        cfg = FollowConfiguration().load_follow_cfg(ROOT / 'config/follow.yaml')['follow']
        args = parse_args(['--camera','webcam','--webcam-device','uvc-x'])
        opts = resolve_motion_options(args, cfg)
        self.assertEqual((opts.camera_fps, opts.max_velocity), (30,.10))
        for velocity in (.01, .05, .10, .15, .20):
            args = parse_args(['--camera', 'webcam', '--max-vel', str(velocity)])
            self.assertEqual(resolve_motion_options(args, cfg).max_velocity, velocity)
        for option, value in (('--gain','2'), ('--max-vel','.21'), ('--fps','60')):
            with self.assertRaises(ValueError):
                resolve_motion_options(parse_args(['--camera','webcam',option,value]), cfg)


class PlanarTests(unittest.TestCase):
    def test_anchor_move_reanchor_and_invalid_frames(self):
        follower = PlanarFollower()
        a = hand()
        for i in range(1,4):
            ready, _ = follower.observe(a, i, i*.033, i*.033, .12)
            self.assertEqual(ready, i == 3)
            if i < 3:
                self.assertFalse(follower.observe(a, i, i*.033, i*.033, .12)[0])
        self.assertFalse(follower.delta.any())
        follower.pose = np.zeros(3)
        for i in range(4, 16):
            x = min(.99, .50 + (i-3)*.08)
            follower.observe(hand(x,1.-x,a.track), i, i*.033, i*.033, .12)
        self.assertEqual(follower.delta[0], 0)
        self.assertGreater(follower.delta[1], 0)
        self.assertGreater(follower.delta[2], 0)
        self.assertLessEqual(np.linalg.norm(follower.delta), .1)
        self.assertFalse(follower.observe(hand(.8,.6), 16, .53, .54, .12)[0])
        self.assertIsNone(follower.pose)
        for i, value in enumerate((None, hand(np.nan), hand(-.1), a), 17):
            self.assertFalse(follower.observe(value, i, .6, .73 if value is a else .61, .12)[0])
            self.assertEqual(follower.count, 0)

    def test_missing_heartbeat_fails_closed(self):
        follower = PlanarFollower(ready_path='nonexistent')
        self.assertFalse(follower.page_active())
        with patch('robot_follow.control.planar.os.stat', return_value=SimpleNamespace(st_mtime=10.)), \
                patch('robot_follow.control.planar.time.time', side_effect=[10.2, 11.1]):
            self.assertTrue(follower.page_active())
            self.assertFalse(follower.page_active())

    def test_full_servo_pause_and_one_hand_only(self):
        config = FollowConfiguration()
        config.apply_follow_cfg(config.load_follow_cfg(ROOT / 'config/follow.yaml'))
        settings = servo.ServoSettings.from_configuration(config)
        parts = ServoComponents.from_configuration(config)
        pinch = mapper()
        robot = Mock()
        robot.is_stopping.return_value = False
        robot.get_command_pos.return_value = np.zeros(6)
        robot.get_gripper_command_deg.return_value = 105.
        obs, commands, rows = TargetObservation(), SimpleQueue(), []
        control = RunControl(gesture_start_allowed=False)
        token = object()
        step = -1
        qd = {}
        grip = {}
        def clock():
            return 10. + step*.01
        def tick():
            nonlocal step
            step += 1
            if step >= 134:
                return True
            if step in (0, 88):
                commands.put('gesture')
            if step in (4, 93):
                commands.put(True)
            if step == 83:
                commands.put(False)
                commands.put(True)  # Pause wins a same-cycle start.
            if step % 3 == 0:
                # Leave time for the filtered palm to confirm outside 3°.
                x = min(.68, .40 + max(0, step-15)*.012) if step < 84 else .30
                sample = hand(x, .9-x*.6, token, .008 if step < 84 else .08)
                if 69 <= step <= 72 or 105 <= step <= 108:
                    sample = None
                publish_sample(obs, sample, '' if sample else '请只显示一只手', clock(), clock())
            return False

        robot.joint_vel_cmd.side_effect = lambda v: qd.update({step:v.copy()})
        robot.set_gripper_deg.side_effect = lambda v: grip.update({step:v})
        def feedback():
            return dict(time=clock()-(.31 if step >= 127 else 0.), actual=np.zeros(6),
                        command=np.zeros(6), read_ms=0., rate_hz=100., source='cache')
        ctx = servo.ServoContext(
            stop_ctrl=SimpleNamespace(is_set=tick,wait=lambda _:None), web_control=True, web_commands=commands,
            lock=threading.Lock(), control=control, follow_enabled=True, robot=robot, servo_state=parts.state,
            observation=obs, near_limit_home=False, feedback_sampler=SimpleNamespace(snapshot=feedback),
            home_joint_pos=np.zeros(6), control_status=dict(error='',active=False,joint_speed=0.),
            axis_q_gate=parts.axis_noise, kf=parts.target_filter, fast_start=parts.fast_start,
            slow_follow=parts.slow_follow, desired_depth=.35, lead_gate=parts.lead, t_tcp_camera=None,
            lambda_gain_xyz=np.full(3,1.5), desired_rotation=np.eye(3), max_vel_cart=.1,
            static_vel_hold=parts.static_hold, stationary_joint_hold=False, stationary_joint_hold_active=[False],
            diag_recorder=SimpleNamespace(log=rows.append), live_publisher=None, feedback_hz=100.,
            compute_tcp_fk_and_jacobian=lambda r,q:(np.array([.1,0.,.35]),np.eye(3),np.eye(6)),
            pause_outside_workspace=None,apply_stationary_joint_hold=None,table_safety_enabled=True,
            planar=PlanarFollower(pinch), gesture_gripper=pinch)
        with patch.object(servo,'time', SimpleNamespace(monotonic=clock)):
            servo._run_servo_loop(ctx, settings)
        self.assertEqual(len(rows), 134)
        self.assertEqual(rows[15]['motion_mode'], 'standby')
        self.assertEqual(rows[27]['motion_mode'], 'confirming')
        self.assertTrue(30 <= min(qd) <= 39)
        self.assertFalse(any(i >= 69 for i in qd))
        self.assertTrue(qd[60][1] > 0 and qd[60][2] > 0)
        self.assertTrue(all(v[0]==0 and np.linalg.norm(v[:3])<=.1 for v in qd.values()))
        self.assertLess(grip[18],120.)
        self.assertEqual(grip[69],105.)
        self.assertGreater(grip[123],105.)
        self.assertFalse(any(83 < i < 102 for i in grip))
        self.assertFalse(rows[83]['following'])
        self.assertFalse(rows[89]['following'])
        self.assertFalse(rows[-1]['following'])
        self.assertIn('反馈过期', rows[-1]['error'])
        self.assertTrue(all('obs_z' not in row for row in rows))
        self.assertIsNone(obs.position_cam)
