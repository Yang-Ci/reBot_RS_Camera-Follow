"""Frame processing combines detector, bridge, tracker and depth gate."""
import unittest
from unittest import mock
from types import SimpleNamespace

import numpy as np

from robot_follow.perception.depth import DepthGate
from robot_follow.perception.depth_sampling import get_median_depth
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

    def test_confirmed_return_establishes_depth_from_the_new_palm(self):
        from robot_follow.perception.palm_identity import Palm, PalmIdentity
        self.gate.direct_palm_depth = True
        identity = self.detector.identity = PalmIdentity()
        self.detector.detected_count = 1
        def detect(image, *, depth, scale, now):
            x = .4 if now < 1.5 else .7
            palm = Palm(0, np.array([x,.4]), .12, 'Right', .4)
            if identity.select([palm],1,now) is None:
                return None,None,None
            return x*640,256,None
        self.detector.detect.side_effect = detect
        self.bridge.update.side_effect = lambda img, uv: (*uv, 'det') if uv else (None,None,None)
        for i in range(8):
            first = self.pipeline.process(self.image, None, .001, 1+i*.03)
        self.assertEqual(first.track['z3d'], .4)
        tracker = self.pipeline.tracker
        for i in range(7):
            frame = self.pipeline.process(self.image, None, .001, 2+i*.03)
            self.assertIsNotNone(frame.pixel)
            self.assertIsNot(tracker, self.pipeline.tracker)
            self.assertEqual(frame.track['z3d'], .4)

    def test_only_remaining_hand_gets_its_own_tracker_and_depth_immediately(self):
        from robot_follow.perception.palm_identity import Palm, PalmIdentity

        self.gate.direct_palm_depth = True
        identity = self.detector.identity = PalmIdentity()
        def detect(image, *, depth, scale, now):
            a = Palm(0, np.array([.3, .4]), .16, 'Right', .35)
            b = Palm(1, np.array([.7, .4]), .11, 'Left', .55)
            palms = [a] if now < 1.04 else [a, b] if now < 1.08 else [b]
            self.detector.detected_count = len(palms)
            index = identity.select(palms, len(palms), now)
            if index is None:
                return None, None, None
            return identity.target.xy[0]*640, 256, object()

        self.detector.detect.side_effect = detect
        self.bridge.update.side_effect = lambda img, uv: (*uv, 'det') if uv else (None, None, None)
        self.pipeline.median_depth = lambda *a, **kw: identity.target.depth
        first = self.pipeline.process(self.image, None, .001, 1.)
        self.assertEqual(first.track['z3d'], .35)
        pair = self.pipeline.process(self.image, None, .001, 1.04)
        self.assertEqual(pair.track['other_palm'].side, 'Left')
        old = self.pipeline.tracker
        sole = self.pipeline.process(self.image, None, .001, 1.08)
        self.assertIsNot(self.pipeline.tracker, old)
        self.bridge.reset.assert_called_once()
        self.assertEqual(sole.track['measured_palm'].side, 'Left')
        self.assertTrue(sole.track['measured_palm'].solo)
        self.assertIsNone(sole.track['other_palm'])
        self.assertFalse(sole.track['z3d_frozen'])
        self.assertAlmostEqual(sole.track['z3d'], .55)
        self.assertAlmostEqual(sole.track['measured_point'][2], .55)
        self.assertAlmostEqual(sole.track['u'], .7*640)
        current = self.pipeline.tracker
        self.pipeline.process(self.image, None, .001, 1.12)
        self.assertIs(self.pipeline.tracker, current)
        self.bridge.reset.assert_called_once()

    def test_supported_depth_can_recover_beyond_single_pixel_range(self):
        self.pipeline.sample_palm_interior = True
        self.pipeline.median_depth = get_median_depth
        self.pipeline.project = lambda u, v, z: (u*z/370., v*z/370., z)
        landmarks = [SimpleNamespace(x=.5, y=.5) for _ in range(21)]
        landmarks[0].y = 280/480
        landmarks[5].x, landmarks[17].x = 300/640, 340/640
        self.detector.detect.return_value = (320., 240., landmarks)
        self.bridge.update.return_value = (320., 240., 'det')
        depth = np.full((480, 640), 1200, np.uint16)
        for i in range(8):
            frame = self.pipeline.process(self.image, depth, .001, now=1+i*.03)
        self.assertEqual(frame.track['z3d'], 0.)
        depth[252:269, 301:340] = 740
        for i in range(5):
            frame = self.pipeline.process(self.image, depth, .001, now=2+i*.03)
            self.assertAlmostEqual(frame.track['z3d'], 0. if i < 4 else .74, places=5)

    def bottom_edge_palm(self):
        self.pipeline.sample_palm_interior = True
        self.pipeline.median_depth = get_median_depth
        self.pipeline.project = lambda u, v, z: (u*z/370., v*z/370., z)
        landmarks = [SimpleNamespace(x=.5, y=456/480) for _ in range(21)]
        landmarks[0].y = 514/480
        landmarks[5].x, landmarks[17].x = 294/640, 346/640
        self.detector.detect.return_value = (320., 456., landmarks)
        self.bridge.update.return_value = (320., 456., 'det')
        return landmarks

    def test_partial_palm_reacquires_at_70cm_when_original_midpoints_are_off_screen(self):
        self.bottom_edge_palm()
        depth = np.full((480, 640), 1250, dtype=np.uint16)
        depth[464:477, 299:342] = 700
        for i in range(5):
            frame = self.pipeline.process(self.image, depth, .001, now=1+i*.025)
            self.assertEqual(frame.track['depth_source'], 'palm_interior')
            self.assertAlmostEqual(frame.track['z3d'], 0. if i<4 else .7, places=5)

    def test_edge_windows_reject_conflicting_plausible_depths_or_a_single_patch(self):
        landmarks = self.bottom_edge_palm()
        depth = np.zeros((480, 640), dtype=np.uint16)
        depth[466:471, 302:307] = 550
        depth[466:471, 334:339] = 550
        self.assertAlmostEqual(self.pipeline._interior_depth(depth, .001, landmarks, depth.shape), .55)
        depth[466:471, 334:339] = 750
        # The only two visible windows with returns disagree by 20 cm.
        for present in (2, 1):
            with self.subTest(windows=present):
                self.assertEqual(self.pipeline._interior_depth(depth, .001, landmarks, depth.shape), 0.)
            depth[466:471, 334:339] = 0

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
