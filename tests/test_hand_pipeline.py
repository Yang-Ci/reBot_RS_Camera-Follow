"""Frame processing combines detector, bridge, tracker and depth gate."""
import unittest
from unittest import mock

import numpy as np

from robot_follow.perception.depth import DepthGate
from robot_follow.perception.pipeline import HandPipeline


class Tracker:
    def __init__(self):
        self.track = None
    def update(self, detection):
        if detection is None:
            return None
        u, v = detection
        self.track = {'u': u, 'v': v, 'lost': 0, 'x3d': 0, 'y3d': 0, 'z3d': 0}
        return self.track


class HandPipelineTests(unittest.TestCase):
    def setUp(self):
        self.image = np.zeros((480, 640, 3), dtype=np.uint8)
        self.detector = mock.Mock()
        self.bridge = mock.Mock()
        self.gate = DepthGate(desired_depth=.35, max_jump=.08, max_step=.05,
                              freeze_seconds=.3, depth_filter=lambda value: value)
        self.pipeline = HandPipeline(detector=self.detector, bridge=self.bridge,
                                     tracker_factory=Tracker, depth_gate=self.gate,
                                     median_depth=lambda *args, **kwargs: .4,
                                     project=lambda u, v, z: (u*z, v*z, z))

    def test_fresh_detection_accumulates_depth_and_keeps_landmarks(self):
        landmarks = object()
        self.detector.detect.return_value = (100., 100., landmarks)
        self.bridge.update.return_value = (100., 100., 'det')
        for i in range(5):
            frame = self.pipeline.process(self.image, None, .001, now=1 + i*.01)
        self.assertIs(frame.landmarks, landmarks)
        self.assertFalse(frame.track['bridged'])
        self.assertAlmostEqual(frame.track['z3d'], .4)

    def test_optical_flow_bridge_never_supplies_landmarks(self):
        self.detector.detect.return_value = (None, None, object())
        self.bridge.update.return_value = (100., 120., 'lk')
        frame = self.pipeline.process(self.image, None, .001, now=1.)
        self.assertIsNone(frame.landmarks)
        self.assertTrue(frame.track['bridged'])

    def test_depth_comes_from_this_frames_hand_even_if_filtered_pixel_lags(self):
        from robot_follow.perception.depth_sampling import get_median_depth
        self.pipeline.median_depth = get_median_depth
        self.detector.detect.return_value = (140., 120., object())
        self.bridge.update.return_value = (140., 120., 'det')
        self.pipeline.tracker.update = lambda _: {'u': 100., 'v': 120., 'lost': 0}
        depth = np.full((480, 640), 1100, np.uint16)
        depth[112:129, 132:149] = 350
        for i in range(5):
            frame = self.pipeline.process(self.image, depth, .001, now=i*.03)
        self.assertAlmostEqual(frame.track['z3d'], .35)
        self.assertEqual(get_median_depth(depth, .001, -12, 120), 0.)

    def test_foreground_depth_survives_background_majority_and_small_window_holes(self):
        from robot_follow.perception.depth_sampling import get_median_depth
        self.pipeline.median_depth = get_median_depth
        self.detector.detect.return_value = (140., 120., object())
        self.bridge.update.return_value = (140., 120., 'det')
        depth = np.full((480, 640), 400, np.uint16)
        for i in range(5):
            self.pipeline.process(self.image, depth, .001, now=i*.03)
        depth.fill(1350)
        depth[119:122, 144:147] = 400
        self.assertAlmostEqual(get_median_depth(depth, .001, 140, 120), 1.35)
        frame = self.pipeline.process(self.image, depth, .001, now=.15)
        self.assertAlmostEqual(frame.track['z3d'], .4)
        self.assertFalse(frame.track['z3d_frozen'])

    def test_infrared_gripper_region_is_excluded(self):
        self.pipeline.infrared = True
        self.detector.detect.return_value = (320., 300., None)
        self.bridge.update.return_value = (None, None, 'none')
        frame = self.pipeline.process(self.image, None, .001, now=1.)
        self.bridge.reset.assert_called_once()
        self.assertIsNone(frame.track)

    def test_reset_clears_tracking_and_depth_state(self):
        self.detector.detect.return_value = (100., 100., None)
        self.bridge.update.return_value = (100., 100., 'det')
        for i in range(5):
            self.pipeline.process(self.image, None, .001, now=1 + i*.01)
        old_tracker = self.pipeline.tracker
        new_filter = lambda value: value
        self.pipeline.reset(new_filter)
        self.assertIsNot(self.pipeline.tracker, old_tracker)
        self.assertEqual(self.gate.reference, 0.)
        self.assertIs(self.gate.depth_filter, new_filter)
        self.bridge.reset.assert_called_once()


if __name__ == '__main__':
    unittest.main()
