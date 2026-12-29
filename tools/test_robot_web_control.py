#!/usr/bin/env python3
"""Exercise web-managed process lifecycle without opening CAN or a camera."""
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import socket
import sys
import tempfile
import unittest
import time
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'web'))
from robot_process import RobotProcess, speed_presets, validate_motion_settings
sys.path.insert(0, str(ROOT / 'tests'))
from hand_fixtures import add_calibration


class FakeProcess:
    pid = 12345
    def __init__(self, *args, **kwargs):
        self.args = args[0]
        self.kwargs = kwargs
        self.signals = []
        self.returncode = None
    def poll(self):
        return self.returncode
    def send_signal(self, sig):
        self.signals.append(sig)
    def terminate(self):
        self.signals.append(signal.SIGTERM)
        self.returncode = 0
    def wait(self, timeout=None):
        return self.returncode


class RobotProcessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.project = Path(self.tmp.name)
        (self.project / '.venv-arm/bin').mkdir(parents=True)
        (self.project / '.venv-arm/bin/python').touch()
        add_calibration(self.project)
        self.robot = RobotProcess(self.project)
        self.other = mock.patch.object(self.robot, '_other_controller', return_value=False)
        self.other.start()
        self.popen = mock.patch('robot_process.subprocess.Popen', side_effect=FakeProcess)
        self.popen.start()
    def tearDown(self):
        if self.robot.process is not None:
            self.robot.process.returncode = 0
            self.robot.status()
        self.popen.stop(); self.other.stop(); self.tmp.cleanup()

    def test_start_ready_follow_pause_shutdown(self):
        self.robot.start()
        process = self.robot.process
        self.assertIn('--web-control', process.args)
        self.assertNotIn('--web-auto-follow', process.args)
        self.assertEqual(process.args[process.args.index('--home-j34-tolerance') + 1], '3.5')
        self.assertEqual(process.kwargs['env']['REBOT_WEB_PREVIEW_PATH'], str(self.robot.preview_path))
        self.assertEqual(process.kwargs['env']['REBOT_TELEMETRY_PORT'], str(self.robot.telemetry.port))
        self.assertEqual(process.kwargs['env']['REBOT_TELEMETRY_TOKEN'], self.robot.telemetry.token)
        self.assertIsNone(self.robot.camera_frame())
        self.robot.preview_path.write_bytes(b'jpeg')
        self.assertEqual(self.robot.camera_frame(), b'jpeg')
        os.utime(self.robot.preview_path, (time.time() - 2,) * 2)
        self.assertIsNone(self.robot.camera_frame())
        self.assertNotIn('--no-gripper', process.args)
        self.assertNotIn('--keep-gripper-position', process.args)
        self.assertEqual(process.args[process.args.index('--max-vel') + 1], '0.25')
        self.assertFalse(self.robot.status()['ready'])
        with self.assertRaises(RuntimeError): self.robot.follow(True)
        self.robot.ready_path.write_text(str(process.pid))
        self.assertTrue(self.robot.status()['ready'])
        self.robot.follow(True); self.robot.follow(True); self.robot.follow(False)
        self.assertEqual(process.signals, [signal.SIGUSR1, signal.SIGUSR1, signal.SIGUSR2])
        self.robot.shutdown(); self.robot.shutdown()
        self.assertEqual(process.signals[-1], signal.SIGINT)
        self.assertEqual(process.signals.count(signal.SIGINT), 1)
        self.assertFalse(self.robot.status()['ready'])
        with self.assertRaises(RuntimeError): self.robot.follow(True)
        process.returncode = 0
        self.assertFalse(self.robot.status()['running'])
        self.assertIsNone(self.robot.telemetry)
        self.assertFalse(self.robot.preview_path.exists())

    def test_absolute_default_can_start_with_just_model_offsets(self):
        config = self.project / 'config'
        (config / 'joint_offset.json').write_text(json.dumps({'joint_offset_rad': [.01] * 6}))
        pose = [.2, .45, .45, -.13, .07, -.1]
        (config / 'home_pose.json').write_text(json.dumps({'home_joint_pos': pose}))
        self.assertEqual(self.robot.homes.check_default(), pose)
        self.robot.start()
        self.assertNotIn('--home-file', self.robot.process.args)

    def test_stationary_joint_hold_is_validated_forwarded_and_reported(self):
        for value, flag in [(True, '--stationary-joint-hold'), (False, '--no-stationary-joint-hold')]:
            with self.subTest(value=value):
                self.robot.start(stationary_joint_hold=value)
                self.assertIn(flag, self.robot.process.args)
                self.assertIs(self.robot.status()['stationary_joint_hold'], value)
                self.robot.process.returncode = 0
                self.robot.status()
                self.robot.process = None
        for invalid in ('false', 1, [], {}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.robot.start(stationary_joint_hold=invalid)
        self.assertIsNone(self.robot.process)

    def test_medium_sets_gain_speed_and_safe_home_speed(self):
        self.robot.start('medium', False)
        args = self.robot.process.args
        for flag, value in (('--gain', '1.9'), ('--gain-x', '1.9'),
                            ('--max-vel', '0.25')):
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertNotIn('--home-speed', args)  # Use the controller's shared HOME default.
        self.assertIn('--keep-gripper-position', args)

    def test_custom_motion_is_applied_and_cannot_be_changed_while_running(self):
        motion = {'gain': 1.8, 'gain_x': 1.7, 'max_vel': .2}
        self.robot.start('medium', False, motion=motion)
        args = self.robot.process.args
        for flag, value in (('--gain', '1.8'), ('--gain-x', '1.7'),
                            ('--max-vel', '0.2')):
            self.assertEqual(args[args.index(flag) + 1], value)
        self.assertNotIn('--home-speed', args)
        self.assertEqual(self.robot.status()['motion_settings'], motion)
        with self.assertRaises(RuntimeError):
            self.robot.start('medium', False, motion=motion)

    def test_invalid_custom_motion_never_starts_process(self):
        valid = {'gain': 1.9, 'gain_x': 1.9, 'max_vel': .25}
        invalid = [None, {}, {'gain': 1, 'gain_x': 1},
                   {**valid, 'gain': float('nan')}, {**valid, 'gain_x': float('inf')},
                   {**valid, 'gain': True}, {**valid, 'gain_x': 2.51},
                   {**valid, 'max_vel': 0}, {**valid, 'max_vel': .71},
                   {**valid, 'max_vel': '0.25'}, {**valid, 'extra': 1}]
        for motion in invalid:
            with self.subTest(motion=motion), self.assertRaises(ValueError):
                validate_motion_settings(motion)
        with self.assertRaises(ValueError):
            self.robot.start('medium', False, motion={**valid, 'max_vel': .71})
        self.assertIsNone(self.robot.process)

    def test_presets_follow_camera_profile_without_changing_them(self):
        config = self.project / 'config'
        config.mkdir(exist_ok=True)
        (config / 'follow.yaml').write_text('follow:\n  gain: 2.35\n  gain_x: 2.4\n  max_vel: 0.7\n')
        (config / 'follow_gemini336.yaml').write_text('follow:\n  gain: 2.1\n')
        presets = speed_presets(self.project)
        self.assertEqual(presets['configured'], {'gain': 2.1, 'gain_x': 2.4, 'max_vel': .7})
        self.assertEqual(presets['medium'], {'gain': 1.9, 'gain_x': 1.9, 'max_vel': .25})

    def test_guard_options_external_controller_and_duplicate_start(self):
        with self.assertRaises(ValueError): self.robot.start('invalid', False)
        with self.assertRaises(ValueError): self.robot.start('slow', 'false')
        with mock.patch.object(self.robot, '_other_controller', return_value=True):
            with self.assertRaises(RuntimeError): self.robot.start()
        self.robot.start('configured', True)
        self.assertNotIn('--no-gripper', self.robot.process.args)
        self.assertNotIn('--gain', self.robot.process.args)
        with self.assertRaises(RuntimeError): self.robot.start()
        self.robot.ready_path.write_text('999')
        self.assertFalse(self.robot.status()['ready'])

    def test_second_dashboard_cannot_start_same_robot(self):
        self.robot.start()
        second = RobotProcess(self.project)
        with mock.patch.object(second, '_other_controller', return_value=False):
            with self.assertRaises(RuntimeError): second.start()
        self.robot.process.returncode = 0
        self.robot.status()
        with mock.patch.object(second, '_other_controller', return_value=False):
            second.start()
        second.process.returncode = 0
        second.status()

    def test_live_telemetry_is_bound_to_running_session(self):
        self.robot.start()
        token, port = self.robot.telemetry.token, self.robot.telemetry.port
        packet = {'token': token, 'row': {'host_time': str(time.monotonic())}}
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sender:
            sender.sendto(json.dumps(packet).encode(), ('127.0.0.1', port))
        deadline = time.monotonic() + 1.0
        sample = None
        while sample is None and time.monotonic() < deadline:
            sample = self.robot.live_telemetry()
            if sample is None:
                time.sleep(.01)
        self.assertIsNotNone(sample)
        self.robot.process.returncode = 0
        self.assertIsNone(self.robot.live_telemetry())
        self.assertIsNone(self.robot.telemetry)

    def test_shutdown_during_startup_never_force_kills(self):
        self.robot.start()
        self.robot.shutdown()
        self.assertEqual(self.robot.process.signals, [signal.SIGINT])
        self.assertTrue(self.robot.status()['stopping'])

    def test_selected_305_is_verified_and_passed_to_controller(self):
        with mock.patch.object(self.robot, 'cameras', return_value=[{'serial': '305', 'name': 'Orbbec Gemini 305'}]):
            with self.assertRaises(ValueError):
                self.robot.start(serial='other', camera='gemini305')
            self.assertIsNone(self.robot.process)
            with self.assertRaises(ValueError):
                self.robot.start(serial='305', camera='gemini305', fps=90)
            config = self.project / 'config'
            config.mkdir(exist_ok=True)
            (config / 'follow_gemini305.yaml').write_bytes((ROOT / 'config/follow_gemini305.yaml').read_bytes())
            self.robot.start(serial='305', camera='gemini305', fps=60, stationary_joint_hold=True)
        args = self.robot.process.args
        self.assertIn('--no-stationary-joint-hold', args)
        self.assertFalse(self.robot.status()['stationary_joint_hold'])
        self.assertEqual(args[args.index('--fps') + 1], '60')
        self.assertEqual([args[args.index(k)+1] for k in ('--gain', '--gain-x', '--max-vel')],
                         ['2.1', '2.1', '0.4'])
        self.assertEqual(self.robot.status()['camera_fps'], 60)
        self.assertEqual(args[args.index('--camera') + 1], 'gemini305')
        self.assertEqual(self.robot.process.kwargs['env']['REBOT_CAMERA_SERIAL'], '305')

    def test_webcam_selected_speed_reaches_controller(self):
        camera = dict(model='webcam', serial='uvc-1234')
        presets = speed_presets(self.project, 'webcam')
        for speed, velocity in [('fine', .05), ('slow', .10), ('medium', .15), ('fast', .20), ('custom', .12)]:
            with self.subTest(speed=speed), mock.patch.object(self.robot, 'cameras', return_value=[camera]):
                if speed != 'custom':
                    self.assertEqual(presets[speed]['max_vel'], velocity)
                motion = dict(gain=1.5, gain_x=1.5, max_vel=velocity) if speed == 'custom' else None
                self.robot.start(camera='webcam', serial=camera['serial'], speed=speed, motion=motion)
                args = self.robot.process.args
                self.assertEqual(float(args[args.index('--max-vel')+1]), velocity)
                self.assertEqual(args[args.index('--detector-backend')+1], 'cpu')
                self.assertEqual(self.robot.status()['speed_mode'], speed)
                self.assertEqual(self.robot.status()['motion_settings']['max_vel'], velocity)
                self.robot.process.returncode = 0
                self.robot.status()
                self.robot.process = None

    def test_webcam_requires_device_and_valid_speed(self):
        camera = dict(model='webcam', serial='uvc-1234')
        with mock.patch.object(self.robot, 'cameras', return_value=[camera]):
            with self.assertRaises(ValueError):
                self.robot.start(speed='slow', camera='webcam')
            with self.assertRaises(ValueError):
                self.robot.start(speed='custom', camera='webcam', serial=camera['serial'])
            with self.assertRaises(ValueError):
                self.robot.start(speed='custom', camera='webcam', serial=camera['serial'],
                                 motion=dict(gain=1.5, gain_x=1.5, max_vel=.21))
            with self.assertRaises(ValueError):
                self.robot.start(speed='slow', camera='webcam', serial=camera['serial'],
                                 motion=dict(gain=1.5, gain_x=1.5, max_vel=.2))
            with self.assertRaises(ValueError):
                self.robot.start(speed='slow', camera='webcam', serial='uvc-other')
            self.robot.start(camera='webcam', serial=camera['serial'])
        self.assertEqual(self.robot.status()['speed_mode'], 'slow')
        self.assertEqual(self.robot.status()['motion_settings']['max_vel'], .10)
        self.assertEqual(self.robot.status()['camera_model'], 'webcam')
        self.assertEqual(self.robot.status()['camera_serial'], camera['serial'])
        self.assertIn('--no-stationary-joint-hold', self.robot.process.args)
        self.assertNotIn('--no-gripper', self.robot.process.args)
        self.assertEqual(self.robot.process.kwargs['env']['REBOT_CAMERA_SERIAL'], camera['serial'])
        with self.assertRaises(RuntimeError):
            self.robot.webcam_heartbeat()
        self.robot.ready_path.write_text(str(self.robot.process.pid))
        self.assertTrue(self.robot.webcam_heartbeat()['ok'])
        self.assertEqual(self.robot.process.signals, [])
        self.robot.follow(True)
        self.robot.follow(False)
        self.assertEqual(self.robot.process.signals, [signal.SIGUSR1, signal.SIGUSR2])

    def test_d435i_speed_presets_and_distance_selection(self):
        profile = 'config/follow_d435i.yaml'
        (self.project / profile).write_bytes((ROOT / profile).read_bytes())
        presets = speed_presets(self.project, 'd435i')
        self.assertEqual([presets[key]['max_vel'] for key in ('slow', 'medium', 'fast', 'configured')],
                         [.10, .30, .40, .70])
        self.assertEqual(presets['configured'], {'gain': 3.5, 'gain_x': 2.5, 'max_vel': .70})
        camera = {'serial': 'chosen', 'model': 'd435i'}
        for value in (34, 42, 51, True, '40', 40.5):
            with self.assertRaises(ValueError):
                self.robot.start(camera='d435i', distance_cm=value)
        with self.assertRaises(ValueError):
            self.robot.start(camera='gemini336', distance_cm=40)
        self.assertIsNone(self.robot.process)
        with mock.patch.object(self.robot, 'cameras', return_value=[camera]):
            for value in (None, 35, 40, 45, 50):
                self.robot.start(serial='chosen', camera='d435i', distance_cm=value)
                args = self.robot.process.args
                self.assertEqual(float(args[args.index('--distance') + 1]), (value or 50) / 100.)
                self.assertEqual(self.robot.status()['distance_cm'], value or 50)
                self.assertEqual(self.robot.status()['speed_mode'], 'configured')
                for option, expected in (('--gain', 3.5), ('--gain-x', 2.5), ('--max-vel', .70)):
                    self.assertEqual(float(args[args.index(option) + 1]), expected)
                self.robot.process.returncode = 0
                self.assertIsNone(self.robot.status()['distance_cm'])
                self.robot.process = None

    def test_cameras_use_selected_device_without_hand_eye_file(self):
        (self.project / 'config/follow_d435i.yaml').write_bytes((ROOT / 'config/follow_d435i.yaml').read_bytes())
        for model in ('gemini2', 'd435i'):
            with self.subTest(model=model), mock.patch.object(self.robot, 'cameras', return_value=[{'serial': 'chosen', 'model': model}]):
                with self.assertRaises(ValueError):
                    self.robot.start(serial='other', camera=model)
                self.robot.start(serial='chosen', camera=model)
                self.assertEqual(self.robot.process.args[self.robot.process.args.index('--camera') + 1], model)
                self.robot.process.returncode = 0
                self.robot.status()
                self.robot.process = None

    def test_camera_preview_handoff_keeps_selected_camera(self):
        with mock.patch.object(self.robot, 'cameras', return_value=[{'serial': 'test336'}]):
            self.robot.preview_start('test336')
        preview = self.robot.preview_process
        self.assertTrue(self.robot.status()['preview_running'])
        self.robot.start()
        self.assertEqual(preview.signals, [signal.SIGTERM])
        self.assertEqual(self.robot.process.kwargs['env']['REBOT_CAMERA_SERIAL'], 'test336')
        self.assertFalse(self.robot.status()['preview_running'])
        with self.assertRaises(RuntimeError):
            self.robot.preview_stop()


class HttpSecurityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location('web_dashboard', ROOT / 'web/server.py')
        cls.web = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.web)

    def request(self, origin, host='127.0.0.1:8765', body=b'{"confirm_home":true}', content_type='application/json', path='/api/robot/start'):
        from email.message import Message
        handler = object.__new__(self.web.Handler)
        handler.headers = Message()
        handler.headers['Host'] = host
        if origin is not None: handler.headers['Origin'] = origin
        handler.headers['Content-Type'] = content_type
        handler.headers['Content-Length'] = str(len(body))
        handler.client_address = ('127.0.0.1', 1234)
        handler.server = type('Server', (), {'server_address': ('127.0.0.1', 8765)})()
        handler.path = path; handler.rfile = io.BytesIO(body)
        handler.send_json = mock.Mock()
        handler.do_POST()
        return handler.send_json.call_args.args

    def test_home_preview_uses_offsets_and_keeps_saved_pose_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp)
            (project / 'assets').symlink_to(ROOT / 'assets', target_is_directory=True)
            (project / 'config').mkdir()
            (project / 'config/joint_offset.json').write_text(json.dumps({'joint_offset_rad': [0.1]*6}))
            (project / 'config/home_pose.json').write_text(json.dumps({'home_joint_pos': [0.2]*6}))
            saved = [{'id': 'a'*64, 'name': '桌面', 'degrees': [0.]*6}]
            with mock.patch.object(self.web, 'PROJECT', project), \
                    mock.patch.object(self.web.controller.homes, 'list', return_value=saved):
                result = self.web.homes_response()
                self.assertAlmostEqual(result['default']['model_joints'][0], .3)
                self.assertAlmostEqual(result['profiles'][0]['model_joints'][0], .1)
                self.assertEqual(result['profiles'][0]['degrees'], [0.]*6)
                self.assertEqual(result['default']['error'], '')
                self.assertEqual(result['zero']['error'], '')
                self.assertEqual(result['zero']['j6_limit_source'], 'urdf')
                self.assertNotIn('zero_changed_at', result['zero'])
                self.assertEqual(result['zero']['model_joints'], [.1]*6)

    def test_origin_and_content_type_guard(self):
        with mock.patch.object(self.web.controller, 'start', return_value={'ok': True}) as start:
            self.assertEqual(self.request('https://attacker.example')[0], 403)
            self.assertEqual(self.request(None)[0], 403)
            self.assertEqual(self.request('http://127.0.0.1:8765', content_type='text/plain')[0], 403)
            start.assert_not_called()
            self.assertEqual(self.request('http://127.0.0.1:8765')[0], 200)
            start.assert_called_once_with()

    def test_old_dashboard_cannot_start_removed_mode(self):
        with mock.patch.object(self.web.controller, 'start', return_value={'ok': True}) as start:
            for value in (True, None, 'false'):
                body = json.dumps({'confirm_home': True, 'compliant_follow': value}).encode()
                self.assertEqual(self.request('http://127.0.0.1:8765', body=body)[0], 400)
            start.assert_not_called()
            body = b'{"confirm_home":true,"compliant_follow":false}'
            self.assertEqual(self.request('http://127.0.0.1:8765', body=body)[0], 200)
            start.assert_called_once_with()

    def test_selected_d435i_distance_reaches_controller(self):
        with mock.patch.object(self.web.controller, 'start', return_value={'ok': True}) as start:
            body = b'{"confirm_home":true,"camera":"d435i","distance_cm":45}'
            self.assertEqual(self.request('http://127.0.0.1:8765', body=body)[0], 200)
            start.assert_called_once_with(camera='d435i', distance_cm=45)

    def test_motion_validation_before_start(self):
        with mock.patch.object(self.web.controller, 'start', return_value={'ok': True}) as start:
            for confirmation in (None, False, 1, 'true'):
                body = json.dumps({'confirm_home': confirmation}).encode()
                self.assertEqual(self.request('http://127.0.0.1:8765', body=body)[0], 400)
            for motion in (None, {}, {'gain': 1.9, 'gain_x': 1.9, 'max_vel': .71},
                           {'gain': True, 'gain_x': 1.9, 'max_vel': .25}):
                body = json.dumps({'confirm_home': True, 'motion': motion}).encode()
                self.assertEqual(self.request('http://127.0.0.1:8765', body=body)[0], 400)
            start.assert_not_called()
            body = json.dumps({'confirm_home': True, 'speed': 'medium', 'gripper': False,
                               'motion': {'gain': 1.9, 'gain_x': 1.9, 'max_vel': .25}}).encode()
            self.assertEqual(self.request('http://127.0.0.1:8765', body=body)[0], 200)
            self.assertEqual(start.call_args.kwargs['motion']['max_vel'], .25)
            self.assertIs(start.call_args.kwargs['gripper'], False)

    def test_gravity_requires_explicit_confirmation_and_local_origin(self):
        with mock.patch.object(self.web.controller, 'start_gravity', return_value={'ok': True}) as start:
            self.assertEqual(self.request('https://attacker.example', body=b'{"confirm_workspace":true}',
                                          path='/api/robot/gravity/start')[0], 403)
            for value in (None, False, 1, 'true'):
                body = json.dumps({'confirm_workspace': value}).encode()
                self.assertEqual(self.request('http://127.0.0.1:8765', body=body,
                                              path='/api/robot/gravity/start')[0], 400)
            start.assert_not_called()
            self.assertEqual(self.request('http://127.0.0.1:8765', body=b'{"confirm_workspace":true}',
                                          path='/api/robot/gravity/start')[0], 200)
            start.assert_called_once_with()

    def test_gravity_save_action_rejects_cross_origin(self):
        with mock.patch.object(self.web.controller, 'save_gravity_home', return_value={'ok': True}) as save:
            body = b'{"name":"test","replace":false}'
            self.assertEqual(self.request('https://attacker.example', body=body,
                                          path='/api/home/gravity-save')[0], 403)
            save.assert_not_called()
            self.assertEqual(self.request('http://127.0.0.1:8765', body=body,
                                          path='/api/home/gravity-save')[0], 200)
            save.assert_called_once_with('test', False)

    def test_gravity_never_falls_back_to_old_csv_feedback(self):
        with mock.patch.object(self.web.controller, 'live_telemetry', return_value=None), \
                mock.patch.object(self.web.controller, 'status', return_value={'process_mode': 'gravity'}), \
                mock.patch.object(self.web, 'read_latest_state') as fallback:
            self.assertFalse(self.web.latest_state()['online'])
            fallback.assert_not_called()

    def test_camera_endpoint_returns_only_current_frame(self):
        handler = object.__new__(self.web.Handler)
        handler.path = '/api/camera.jpg'
        handler.wfile = io.BytesIO()
        handler.send_response = mock.Mock()
        handler.send_header = mock.Mock()
        handler.end_headers = mock.Mock()
        with mock.patch.object(self.web.controller, 'camera_frame', return_value=b'jpeg'), \
             mock.patch.object(self.web.controller, 'camera_frame_info', return_value=(123, 59.7)):
            handler.do_GET()
        handler.send_response.assert_called_with(200)
        handler.send_header.assert_any_call('X-Frame-Id', '123')
        handler.send_header.assert_any_call('X-Capture-Fps', '59.7')
        self.assertEqual(handler.wfile.getvalue(), b'jpeg')
        handler.send_response.reset_mock()
        with mock.patch.object(self.web.controller, 'camera_frame', return_value=None):
            handler.do_GET()
        handler.send_response.assert_called_with(204)

    def test_controller_status_exposes_startup_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'controller.log'
            path.write_text('其他日志\n错误: HOME 等待超时；实际误差(度): [0, 0, -3.08]\nTraceback\n')
            with mock.patch.object(self.web.controller, 'status', return_value={'running': False, 'exit_code': 1}), \
                 mock.patch.object(self.web.controller, 'log_path', path):
                status = self.web.controller_status()
            self.assertEqual(status['error_summary'], 'HOME 等待超时；实际误差(度): [0, 0, -3.08]')


if __name__ == '__main__': unittest.main()
