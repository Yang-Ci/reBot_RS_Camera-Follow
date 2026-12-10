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

    def test_reacquisition_reuses_only_recent_matching_measured_depth(self):
        from robot_follow.perception.palm_identity import PalmIdentity, Palm
        identity = self.detector.identity = PalmIdentity()
        palm = Palm(0, np.array([.5, .4]), .1, 'Right', .4)
        identity.target = palm
        identity.reacquired = True
        self.detector.detect.return_value = (100., 120., None)
        self.bridge.update.return_value = (100., 120., 'det')
        for delay, measured, expected in ((.08,.41,.4), (.08,.60,0.), (.30,.4,0.)):
            self.gate.reset_reference()
            self.gate.reference, self.gate.reference_time = .4, 1.
            identity.seen, palm.depth = 1.+delay, measured
            frame = self.pipeline.process(self.image, None, .001, now=identity.seen)
            self.assertAlmostEqual(frame.track['z3d'], expected)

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

    def test_305_flow_uses_only_existing_depth_reference_until_it_expires(self):
        from robot_follow.perception.palm_identity import PalmIdentity
        self.detector.identity = PalmIdentity()
        self.detector.detect.return_value = (100., 120., None)
        self.bridge.update.return_value = (100., 120., 'det')
        for i in range(5):
            self.pipeline.process(self.image, None, .001, now=1 + i*.02)
        stamp = self.gate.reference_time
        self.detector.detect.return_value = (None, None, None)
        self.detector.identity.allow_bridge = True
        self.bridge.update.return_value = (101., 120., 'lk')
        self.pipeline.median_depth = mock.Mock(side_effect=AssertionError('LK sampled depth'))
        frame = self.pipeline.process(self.image, None, .001, now=stamp + .04)
        self.assertEqual(frame.track['depth_source'], 'held')
        self.assertTrue(frame.track['z3d_frozen'])
        self.assertEqual(self.gate.reference_time, stamp)
        frame = self.pipeline.process(self.image, None, .001, now=stamp + .31)
        self.assertEqual(frame.track['z3d'], 0.)
        self.pipeline.median_depth.assert_not_called()

    def test_overlap_flow_publishes_only_planar_observation(self):
        from robot_follow.perception.palm_identity import PalmIdentity, Palm
        from robot_follow.runtime.observation import TargetObservation
        identity = self.detector.identity = PalmIdentity()
        def palm(i, x): return Palm(i, np.array([x,.4]), .12, 'Right', .4)
        for i in range(3):
            identity.select([palm(0,.4)], 1, 1.+i*.025)
        self.detector.detected_count = 2
        def detect(image, *, depth, scale, now):
            self.assertIsNone(identity.select([palm(0,.394), palm(1,.406)], 2, now))
            return None, None, None
        self.detector.detect.side_effect = detect
        self.gate.reference, self.gate.reference_time = .4, 1.05
        self.bridge.update.return_value = (256., 256., 'lk')
        obs = TargetObservation()
        for t, accepted in ((1.09,True), (1.13,True), (1.23,True), (1.26,False)):
            if not accepted:
                self.bridge.update.return_value = (None,None,None)
            f = self.pipeline.process(self.image, None, .001, now=t)
            obs.publish(f.track, observed_at=t, published_at=t, arrived_at=t, hardware_time=False,
                        identity_state=f.identity_state)
            self.assertEqual(obs.visible, accepted)
            self.assertIsNone(f.landmarks)
            self.assertIsNone(f.world_landmarks)
            if accepted:
                self.assertTrue(obs.bridged and obs.frozen)
                self.assertEqual(f.identity_state, 'verified_flow')
            else:
                self.assertIsNone(obs.position_cam)
            self.assertEqual(identity.seen, 1.05)
            self.assertEqual(self.gate.reference_time, 1.05 if accepted else 0.)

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
