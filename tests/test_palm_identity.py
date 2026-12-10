import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from robot_follow.perception.palm_identity import Palm, PalmIdentity
from robot_follow.perception.pipeline import HandPipeline


def hand(i, x, side='Right', z=.4):
    return Palm(i, np.array([x, .4]), .12, side, z)


class PalmIdentityTests(unittest.TestCase):
    def acquired(self):
        lock = PalmIdentity()
        for i in range(3):
            self.assertEqual(lock.select([hand(0, .4)], 1, .02*i), 0)
        return lock

    def test_reordered_detections_keep_owner_and_reject_a_lone_distractor(self):
        lock = self.acquired()
        for i in range(10):
            owner = i % 2
            frame = [hand(owner, .405 + .004*i), hand(1-owner, .74)]
            self.assertEqual(lock.select(sorted(frame, key=lambda p: p.index), 2, .06+.02*i), owner)
        for i in range(50):
            self.assertIsNone(lock.select([hand(0, .74)], 1, .26+.02*i))
            self.assertFalse(lock.allow_bridge)
        for i in range(32):
            self.assertIsNone(lock.select([], 0, 1.3+.02*i))
        for i in range(3):
            self.assertEqual(lock.select([hand(0, .74)], 1, 2.+.02*i), 0)

    def test_ambiguous_crossing_depth_and_handedness(self):
        lock = self.acquired()
        self.assertIsNone(lock.select([hand(0, .39), hand(1, .41)], 2, .06))
        self.assertEqual(lock.state, 'ambiguous')
        self.assertIsNone(lock.select([], 0, .08))
        self.assertFalse(lock.allow_bridge)
        self.assertEqual(lock.select([hand(0, .4, z=.7), hand(1, .4)], 2, .10), 1)
        self.assertEqual(lock.select([hand(0, .4, 'Left'), hand(1, .41)], 2, .12), 1)

    def test_two_at_start_wait_and_short_solo_loss_bridges(self):
        lock = PalmIdentity()
        for i in range(6):
            self.assertIsNone(lock.select([hand(0,.4), hand(1,.7)], 2, .02*i))
        self.assertEqual(lock.state, 'waiting_single')
        lock = self.acquired()
        lock.select([], 0, .08)
        self.assertTrue(lock.allow_bridge)
        self.assertEqual(lock.select([hand(0,.43)], 1, .12), 0)

    def test_moving_known_competitor_is_excluded_across_timeout(self):
        lock = self.acquired()
        lock.select([hand(0,.40),hand(1,.62,'Left')], 2, .08)
        for i in range(40):
            x = min(.94, .62+i*.02)
            self.assertIsNone(lock.select([hand(0,x,'Left')], 1, .12+i*.04))
        for i in range(3):
            self.assertEqual(lock.select([hand(0,.45)], 1, 1.8+i*.04), 0)

    def test_stale_or_displaced_solo_palm_relocks_on_the_first_observation(self):
        lock = self.acquired()
        for t in (.32, .48):
            self.assertIsNone(lock.select([], 0, t))
        self.assertEqual(lock.select([hand(0,.68)], 1, .62), 0)
        self.assertTrue(lock.reacquired)
        self.assertFalse(np.any(lock.velocity))
        self.assertEqual(lock.select([hand(0,.71,side='Left',z=.69)], 1, .66), 0)
        self.assertFalse(lock.reacquired)
        self.assertEqual(lock.select([], 1, .70), None)

    def test_ambiguity_suppresses_bridge_and_pinch(self):
        detector = SimpleNamespace(identity=self.acquired(), detected_count=2, world_landmarks='old')
        def detect(image, *, depth, scale, now):
            self.assertIsNone(detector.identity.select([hand(0,.39), hand(1,.41)], 2, now))
            return None, None, None
        detector.detect = detect
        bridge = Mock()
        bridge.update.return_value = (None, None, None)
        tracker = Mock()
        tracker.update.return_value = None
        pipeline = HandPipeline(detector=detector, bridge=bridge, tracker_factory=lambda: tracker,
                                depth_gate=Mock(), median_depth=Mock(), project=Mock())
        frame = pipeline.process(np.zeros((48,64,3), np.uint8), None, .001, .06)
        bridge.reset.assert_called_once()
        self.assertIsNone(frame.pixel)
        self.assertIsNone(frame.landmarks)
        self.assertIsNone(frame.world_landmarks)
        self.assertEqual((frame.detected_hands, frame.identity_state), (2,'ambiguous'))
