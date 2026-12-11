import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from robot_follow.perception.palm_identity import Palm, PalmIdentity
from robot_follow.control.palm_continuity import PalmContinuity
from robot_follow.perception.pipeline import HandPipeline


def hand(i, x, side='Right', z=.4):
    return Palm(i, np.array([x, .4]), .12, side, z)


class PalmIdentityTests(unittest.TestCase):
    def acquired(self):
        lock = PalmIdentity()
        for i in range(3):
            self.assertEqual(lock.select([hand(0, .4)], 1, .02*i), 0)
        return lock

    def test_reordered_detections_keep_owner_then_accept_a_persistent_solo_palm(self):
        lock = self.acquired()
        for i in range(10):
            owner = i % 2
            frame = [hand(owner, .405 + .004*i), hand(1-owner, .74)]
            self.assertEqual(lock.select(sorted(frame, key=lambda p: p.index), 2, .06+.02*i), owner)
        for i in range(8):
            self.assertIsNone(lock.select([hand(0, .74)], 1, .26+.02*i))
            self.assertFalse(lock.allow_bridge)
        self.assertEqual(lock.select([hand(0, .74)], 1, .42), 0)
        self.assertTrue(lock.reacquired)
        self.assertEqual(lock.select([hand(0, .74)], 1, .44), 0)
        self.assertFalse(lock.reacquired)
        for i in range(32):
            self.assertIsNone(lock.select([], 0, 1.3+.02*i))
        for i in range(3):
            self.assertEqual(lock.select([hand(0, .74)], 1, 2.+.02*i), 0)

    def test_ekf_keeps_the_visual_path_across_a_short_depth_gap(self):
        lock, gate = PalmIdentity(), PalmContinuity()
        velocity = np.zeros(3)
        for i in range(9):
            t = 1. + .03*i
            x = .35 + .025*i
            palm = hand(0, x)
            self.assertEqual(lock.select([palm], 1, t), 0)
            point = np.array([x - .35, 0., .4])
            if i == 0:
                first_track = palm.visual_track
            self.assertIs(palm.visual_track, first_track)
            if i in (0, 8):
                self.assertTrue(gate.observe(point, palm, None, i, t, velocity, fresh=True))
            else:
                gate.observe(None, None, None, i, t, velocity, fresh=False)
        np.testing.assert_allclose(gate.reference, point)

    def test_ekf_nearby_competing_palm_cannot_vote_for_a_return(self):
        gate = PalmContinuity()
        owner, other = hand(0, .40), hand(1, .50)
        v = np.zeros(3)
        def measured(seq, palm, x):
            competitor = other if palm is owner else None
            return gate.observe(np.array([x, 0., .35]), palm, competitor, seq, seq*.03, v, fresh=True)
        self.assertTrue(measured(0, owner, 0.))
        for i in range(1, 12):
            for _ in range(2):
                self.assertFalse(measured(i, other, .045))
                self.assertEqual(gate.holding, i >= 6)
        for i in range(12, 15):
            self.assertEqual(measured(i, owner, .002), i == 14)

    def test_long_occlusion_rejects_rival_and_recovers_a_displaced_stationary_owner(self):
        lock, gate = PalmIdentity(), PalmContinuity()
        seq = 0

        def measure(x, side, span, fresh=True):
            nonlocal seq
            seq += 1
            t = seq * .04
            palm = hand(0, x, side)
            palm.span = span
            lock.select([palm], 1, t)
            return gate.observe(np.array([x - .5, 0., .4]), palm, None, seq, t,
                                np.zeros(3), fresh=fresh)

        for _ in range(12):
            self.assertTrue(measure(.22, 'Left', .13))
        for _ in range(8):
            self.assertTrue(measure(.22, 'Left', .08))
        for i in range(150):
            self.assertFalse(measure(.80 - i * .001, 'Right', .12))
            self.assertEqual(gate.holding, i >= 5)
        # A brief wrong-side excursion and an optical-flow frame cannot release it.
        self.assertFalse(measure(.42, 'Left', .13))
        self.assertFalse(measure(.42, 'Left', .13, fresh=False))
        for i in range(3):
            self.assertEqual(measure(.42, 'Left', .13), i == 2)
        self.assertTrue(gate.resumed)
        self.assertFalse(gate.holding)

    def test_solo_texture_return_requires_three_distinct_matches(self):
        gate = PalmContinuity()
        old, new = hand(0, .30), hand(0, .70)
        old.texture = np.array([1., 0.])
        new.texture = old.texture.copy()
        old.visual_track, new.visual_track = object(), object()

        def update(seq, palm):
            return gate.observe(np.array([palm.xy[0] - .5, 0., .4]), palm, None,
                                seq, seq * .04, np.zeros(3), fresh=True)

        self.assertTrue(update(1, old))
        self.assertFalse(update(101, new))
        self.assertFalse(update(101, new))
        new.texture = np.array([0., 1.])
        self.assertFalse(update(102, new))
        new.texture = old.texture.copy()
        for i in range(103, 106):
            self.assertEqual(update(i, new), i == 105)
        self.assertTrue(gate.resumed)

    def test_identical_looking_pair_requires_separate_continuous_rival(self):
        lock = self.acquired()
        rival, anchor = lock.target, hand(0, .70)
        lock.recovery_palm, lock.recovery_rival = anchor, rival.visual_track
        for i in range(3):
            frame = [hand(0, .40), hand(1, .68)]
            self.assertEqual(lock.select(frame, 2, .06 + i * .02), 1)
            self.assertIs(frame[1].excluded_track, rival.visual_track)
        frame = [hand(0, .40), hand(1, .41)]
        lock.select(frame, 2, .12)
        self.assertTrue(all(p.excluded_track is None for p in frame))
        frame = [hand(0, .40), hand(1, .68)]
        lock.select(frame, 2, 3.)
        self.assertTrue(all(p.excluded_track is None for p in frame))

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

    def test_short_detector_gap_can_bridge_after_two_separated_hands(self):
        lock = self.acquired()
        self.assertEqual(lock.select([hand(0,.40), hand(1,.82)], 2, .10), 0)
        for t in (.14, .19, .28, .45, .60):
            self.assertIsNone(lock.select([], 0, t))
            self.assertTrue(lock.allow_bridge)
        self.assertIsNone(lock.select([], 0, .601))
        self.assertFalse(lock.allow_bridge)
        self.assertEqual(lock.select([hand(0,.42)], 1, .62), 0)

    def test_a_gap_or_a_second_hand_interrupts_solo_confirmation(self):
        lock = self.acquired()
        pair = [hand(0,.40), hand(1,.62,'Left')]
        lock.select(pair, 2, .08)
        for t in (.12, .17, .23):
            self.assertIsNone(lock.select([pair[1]], 1, t))
        self.assertEqual(lock.select(pair, 2, .25), 0)
        for t in (.29, .35, .58, .62):
            self.assertIsNone(lock.select([pair[1]], 1, t))
        self.assertIsNone(lock.select([], 1, .66))
        self.assertEqual(lock.state, 'no_valid_palm')
        for t in (.70, .77):
            self.assertIsNone(lock.select([pair[1]], 1, t))
        self.assertEqual(lock.select([pair[1]], 1, .86), 1)

    def test_two_separated_known_palms_can_relock_without_an_empty_scene(self):
        lock = self.acquired()
        pair = [hand(0,.4), hand(1,.7,'Left')]
        self.assertEqual(lock.select(pair, 2, .08), 0)
        for t in (.4, .8):
            self.assertIsNone(lock.select([hand(0,.4), hand(1,.41)], 2, t))
        self.assertEqual(lock.select([pair[1], pair[0]], 2, .85), 0)
        self.assertTrue(lock.reacquired)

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
        self.assertEqual(frame.target_wait, '已检测到多只手，等待确认目标')
        from robot_follow.runtime.observation import TargetObservation
        observation = TargetObservation()
        observation.record_frame(None, 'none', target_wait=frame.target_wait)
        self.assertEqual(observation.frame_fields['hand_mode'], 'selecting')
        self.assertEqual(observation.frame_fields['depth_status'], frame.target_wait)
        self.assertEqual((frame.detected_hands, frame.identity_state), (2,'ambiguous'))
