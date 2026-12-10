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
            self.assertEqual(lock.select([hand(0, .4)], 1, .02*i), 0 if i == 2 else None)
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
            self.assertEqual(lock.select([hand(0, .74)], 1, 2.+.02*i), 0 if i==2 else None)

    def test_owner_can_cross_second_palms_pixel_at_a_distinct_depth(self):
        lock = self.acquired()
        lock.select([hand(0, .41), hand(1, .46, z=.64)], 2, .08)
        self.assertEqual(lock.select([hand(0,.45,z=.41)], 1, .12), 0)
        self.assertEqual(lock.other_seen, .08)
        self.assertFalse(lock.reacquired)

    def test_ambiguous_solo_never_overwrites_the_rival_and_clears_on_separation(self):
        lock = self.acquired()
        lock.select([hand(0,.40), hand(1,.49)], 2, .08)
        for i in range(35):
            self.assertIsNone(lock.select([hand(0,.445)], 1, .12+i*.03))
            self.assertEqual(lock.reason, 'overlap')
            self.assertEqual(lock.other_seen, .08)
            self.assertEqual(lock.other.xy[0], .49)
        self.assertIsNone(lock.select([hand(0,.40)], 1, 1.18))
        self.assertEqual(lock.select([hand(0,.40)], 1, 1.21), 0)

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

    def test_solo_palm_can_return_without_continuously_emptying_the_scene(self):
        lock = self.acquired()
        lock.select([], 0, .12)
        lock.select([], 0, .59)  # Empty for .47 s, but the last owner is already stale.
        for i in range(3):
            self.assertEqual(lock.select([hand(0, .70+i*.002)], 1, .62+i*.035),
                             None if i == 0 else 0)
            self.assertEqual(lock.reacquired, i == 1)
        self.assertEqual(lock.select([hand(0, .71)], 1, .74), 0)
        self.assertFalse(lock.reacquired)

    def test_crossing_and_inconsistent_solo_frames_do_not_rearm_on_a_distractor(self):
        lock = self.acquired()
        lock.select([hand(0, .41), hand(1, .70)], 2, .10)
        for i in range(25):
            self.assertIsNone(lock.select([hand(0,.70)], 1, .17 + i*.035))
        # Votes must be consecutive, even when the candidates both resemble the owner.
        self.assertIsNone(lock.select([hand(0,.42)], 1, 1.14))
        self.assertIsNone(lock.select([], 0, 1.18))
        for i in range(3):
            self.assertEqual(lock.select([hand(0,.43)], 1, 1.22 + i*.035), None if i == 0 else 0)

    def test_stale_owner_confirmations_reset_on_an_unstable_candidate(self):
        lock = self.acquired()
        for i, x in enumerate((.40,.75,.42,.75,.42)):
            self.assertIsNone(lock.select([hand(0, x)], 1, 1+i*.025))
        self.assertEqual(lock.select([hand(0,.42)], 1, 1.125), 0)

    def test_relocated_solo_matches_on_second_frame_after_a_second_hand_was_seen(self):
        lock = self.acquired()
        lock.select([hand(0,.40), hand(1,.78)], 2, .08)
        self.assertIsNone(lock.select([hand(0,.13)], 1, .12))
        self.assertEqual(lock.select([hand(0,.14)], 1, .16), 0)
        self.assertTrue(lock.reacquired)

    def test_return_at_new_depth_with_same_physical_span(self):
        for with_rival in (False, True):
            lock = self.acquired()
            lock.max_return_depth = .60
            # At twice the distance, the same palm occupies half the image span.
            lock.target.span, lock.target.depth = .16, .24
            for i in range(3):
                p = hand(1 if with_rival else 0, .48, z=.54)
                p.span = .072
                frame = [hand(0,.14,'Left'), p] if with_rival else [p]
                selected = lock.select(frame, len(frame), .7+i*.04)
                self.assertEqual(selected, p.index if i == 2 else None)
            self.assertTrue(lock.reacquired)

    def test_scaled_match_rejects_unverified_or_competing_candidates(self):
        for side, z, span, rival_side in (
                ('',.54,.072,None), ('Right',0.,.072,None),
                ('Right',.8,.048,None), ('Right',.54,.034,None),
                ('Right',.54,.072,'Right'), ('Right',.54,.072,'')):
            lock = self.acquired()
            lock.max_return_depth = .60
            lock.target.span, lock.target.depth = .16,.24
            for i in range(5):
                p = hand(0,.67,side,z)
                p.span = span
                frame = [p] if rival_side is None else [p, hand(1,.75,rival_side,z)]
                self.assertIsNone(lock.select(frame,len(frame),.7+i*.04))

    def test_clear_owner_can_return_while_two_hands_remain_visible(self):
        lock = self.acquired()
        frame = [hand(0,.80,'Left'), hand(1,.41)]
        self.assertIsNone(lock.select(frame, 2, .70))
        self.assertEqual(lock.select(frame, 2, .74), 1)

    def test_flow_confirmation_requires_space_depth_and_fresh_identity(self):
        lock = self.acquired()
        def agrees(palms, time, xy=(.4,.4)):
            lock.select(palms, len(palms), time)
            return lock.supports_flow(np.asarray(xy)*640., 640, time)
        self.assertTrue(agrees([hand(0,.39), hand(1,.41)], .08))
        self.assertFalse(agrees([hand(0,.39), hand(1,.41)], .09, (.56,.4)))
        self.assertFalse(agrees([hand(0,.37), hand(1,.43)], .10))
        self.assertFalse(agrees([hand(0,.39,z=.37), hand(1,.41,z=.43)], .11))
        self.assertTrue(agrees([hand(0,.39), hand(1,.41)], .23))
        self.assertFalse(agrees([hand(0,.39), hand(1,.41)], .25))

    def test_single_return_with_flipped_side_requires_depth_and_three_consistent_frames(self):
        lock = self.acquired()
        def solo(t, z=.43):
            return lock.select([hand(0, .61, 'Left', z)], 1, t)
        self.assertIsNone(solo(.15))
        self.assertIsNone(solo(.36, z=.70))
        self.assertIsNone(solo(.40))
        self.assertIsNone(solo(.44))
        self.assertIsNone(solo(.48, z=0.))
        self.assertIsNone(solo(.52))
        self.assertIsNone(solo(.56))
        self.assertEqual(solo(.60), 0)
        self.assertTrue(lock.reacquired)

    def test_nearby_known_rival_cannot_use_the_solo_handedness_fallback(self):
        lock = self.acquired()
        lock.select([hand(0, .4), hand(1, .65, 'Left')], 2, .08)
        for i in range(30):
            self.assertIsNone(lock.select([hand(0,.65,'Left')], 1, .12+i*.04))
            self.assertEqual(lock.reason, 'other_hand')

    def test_solo_flow_expires_even_with_an_unbroken_series_of_missing_frames(self):
        lock = self.acquired()
        for t in (.08,.13,.19,.23):
            lock.select([], 0, t)
            self.assertTrue(lock.allow_bridge)
        lock.select([], 0, .25)
        self.assertFalse(lock.allow_bridge)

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
