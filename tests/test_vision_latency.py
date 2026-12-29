"""Verify scheduling and publication order without MediaPipe, a camera or an arm."""
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from robot_follow.control.timing import CameraTimestampCalibrator
from robot_follow.perception.pipeline import HandFrame
from robot_follow.runtime.control import RunControl
from robot_follow.runtime.diagnostics import HAND_FRAME_FIELDS
from robot_follow.runtime.observation import TargetObservation
from robot_follow.runtime.vision import VisionContext, VisionOptions, run_vision


class VisionLatencyTests(unittest.TestCase):
    def test_preview_after_publication_and_backoff_only_on_missing_frame(self):
        control = RunControl()
        observation = TargetObservation(guard_pinch=True)
        lock = Lock()
        events = []
        frames = iter([(None, None, None)] + [(object(), object(), .001)] * 3)
        times = iter((1., 1.01, 1.05))
        rows = []

        def process(*args, **kwargs):
            events.append('inference')
            return HandFrame(None, None, next(times), detected_hands=2, identity_state='waiting_single')

        def record(row):
            self.assertFalse(lock.locked())
            self.assertEqual(row['frame_id'], observation.frame_id)
            rows.append(row)
            events.append('record')

        def submit(*args):
            events.append('preview')
            if len(rows) == 3:
                control.quit_requested.set()

        context = VisionContext(
            options=VisionOptions(headless=True, web_control=True, no_arm=True, follow_enabled=True,
                                  gripper_enabled=False, infrared=False, desired_u=424, desired_v=240,
                                  move_speed_threshold=0., camera_hw_timestamp=False,
                                  depth_filter_cutoff=.75, depth_filter_beta=.03, camera_paced=True),
            camera_session=SimpleNamespace(camera=None, get_frames=lambda: next(frames)),
            control_status={'joint_speed': 0.}, draw_landmarks=None, draw_palm=None,
            gripper_mapper=SimpleNamespace(pinch_px=None, pinch_ratio=None, last_sent=0.),
            hand_pipeline=SimpleNamespace(detector=SimpleNamespace(backend='cpu'),
                                          sample_palm_interior=True, process=process),
            lock=lock, observation=observation, pinch_distance_px=None,
            preview_writer=SimpleNamespace(submit=submit),
            resources=SimpleNamespace(frame_recorder=SimpleNamespace(log=record)),
            robot=None, run_control=control, timestamp_calibrator=CameraTimestampCalibrator(),
            pause_tracking=None, web_shutdown_requested=[False], one_euro_filter=None)
        with patch('robot_follow.runtime.vision.time.sleep') as sleep, patch('builtins.print'):
            run_vision(context)
        sleep.assert_called_once_with(.002)
        self.assertEqual(events, ['inference', 'record', 'preview'] * 3)
        self.assertEqual(rows[-1]['vision_fps'], 40.)  # two intervals spanning 50 ms
        self.assertEqual(rows[-1]['backend'], 'cpu')
        self.assertEqual(rows[-1]['hand_mode'], 'selecting')
        self.assertEqual(set(rows[-1]), set(HAND_FRAME_FIELDS))
        self.assertFalse(observation.visible)
