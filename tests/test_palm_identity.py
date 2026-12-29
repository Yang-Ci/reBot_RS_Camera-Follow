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

    def test_empty_wrist_frame_releases_rival_and_accepts_new_single_hand(self):
        lock = self.acquired()
        lock.release_on_empty = lock.keep_owner = True
        owner = lock.target
        lock.wrist_reference = (owner, .75)
        lock.select([hand(0, .42), hand(1, .75, 'Left')], 2, .08)
        self.assertIsNone(lock.select([hand(0, .75, 'Left')], 1, .12))
        # A malformed detection still counts as a hand in view.
        self.assertIsNone(lock.select([], 1, .16))
        self.assertIsNotNone(lock.target)
        self.assertIsNone(lock.select([], 0, .20))
        self.assertIsNone(lock.target)
        self.assertFalse(lock.allow_bridge)
        self.assertEqual(lock.select([hand(0, .75, 'Left')], 1, .24), 0)
        self.assertTrue(lock.target.uncontested)
        self.assertIsNot(lock.target.visual_track, owner.visual_track)
        np.testing.assert_array_equal(lock.velocity, np.zeros(2))

    def test_two_detections_after_timeout_can_resolve_only_one_in_range(self):
        lock = self.acquired()
        lock.keep_owner = True
        lock.wrist_reference = (lock.target, .75)
        self.assertEqual(lock.select([hand(0, .42), hand(1, .10, z=1.02)], 2, .08), 0)
        self.assertIsNone(lock.select([hand(0, .11, z=1.02)], 1, .12))
        self.assertIsNone(lock.select([hand(0, .11, z=.65), hand(1, .62)], 2, .47))
        self.assertEqual(lock.select([hand(0, .11, z=1.03), hand(1, .63)], 2, .51), 1)
        self.assertTrue(lock.reacquired)
        self.assertFalse(lock.target.matched_owner)

    def test_wrist_does_not_transfer_control_to_remaining_rival(self):
        lock = self.acquired()
        lock.keep_owner = True
        token = lock.target.visual_track
        self.assertEqual(lock.select([hand(0, .72), hand(1, .41)], 2, .08), 1)
        self.assertTrue(lock.target.matched_owner)
        self.assertFalse(lock.target.solo)
        self.assertIsNone(lock.select([hand(0, .72)], 1, .12))
        self.assertEqual(lock.state, 'waiting_owner')
        self.assertIs(lock.target.visual_track, token)
        self.assertEqual(lock.select([hand(0, .42)], 1, .16), 0)
        self.assertIs(lock.target.visual_track, token)
        self.assertTrue(lock.target.solo)

    def test_wrist_holds_when_both_palms_overlap_and_pause_releases_lock(self):
        lock = self.acquired()
        lock.keep_owner = True
        self.assertIsNone(lock.select([hand(0, .40), hand(1, .42)], 2, .08))
        self.assertTrue(lock.ambiguous_palms)
        self.assertFalse(lock.allow_bridge)
        self.assertIsNone(lock.select([hand(0, .75)], 1, .12))
        lock.keep_owner = False
        self.assertEqual(lock.select([hand(0, .75)], 1, .16), 0)
        self.assertTrue(lock.reacquired)

    def test_wrist_rechecks_a_split_at_the_edge_from_fresh_solo_frames(self):
        def clipped(i, x, side=''):
            return Palm(i, np.array([x, .553]), .073, side, .49, image_height=480/848)

        lock = PalmIdentity()
        lock.select([clipped(0, .67, 'Right')], 1, .01)
        token = lock.target.visual_track
        lock.keep_owner = True
        self.assertEqual(lock.select([clipped(0, .675), clipped(1, .736)], 2, .05), 0)
        for now, x in ((.09, .765), (.13, .778), (.21, .794)):
            self.assertIsNone(lock.select([clipped(0, x)], 1, now))
            self.assertIs(lock.target.visual_track, token)
        self.assertEqual(lock.select([clipped(0, .81, 'Right')], 1, .25), 0)
        self.assertTrue(lock.reacquired)
        self.assertIsNot(lock.target.visual_track, token)
        np.testing.assert_array_equal(lock.velocity, np.zeros(2))

    def test_overlap_updates_provisional_location_but_never_commands_from_it(self):
        lock = self.acquired()
        lock.keep_owner = True
        owner = lock.target
        for now, x in ((.08, .46), (.12, .52), (.16, .58), (.20, .64)):
            self.assertIsNone(lock.select([hand(0, x, 'Left'), hand(1, x+.01)], 2, now))
            self.assertIs(lock.target, owner)
            self.assertFalse(lock.allow_bridge)
        self.assertIsNone(lock.select([hand(0, .68)], 1, .24))
        self.assertIsNone(lock.select([hand(0, .72)], 1, .28))
        self.assertEqual(lock.select([hand(0, .75)], 1, .32), 0)
        self.assertTrue(lock.reacquired)
        self.assertIsNot(lock.target.visual_track, owner.visual_track)

    def test_out_of_range_track_cannot_block_depth_confirmed_return(self):
        lock = self.acquired()
        reference = lock.target
        lock.select([hand(0, .05, 'Left', 1.4)], 1, .10)
        lock.wrist_reference = (reference, .75)
        for now in (.14, .18):
            self.assertEqual(lock.select([hand(0, .05, 'Left', 1.4), hand(1, .60, 'Right', .44)], 2, now), 1)
            self.assertFalse(lock.target.solo)
            self.assertEqual(lock.target.matched_owner, now == .18)
        for side, depth in (('Left', .44), ('Right', .71), ('Right', 0.)):
            lock.candidates = (hand(0, .05, 'Left', 1.4), hand(1, .60, side, depth))
            self.assertIsNone(lock._return_in_range())

    def test_reordered_detections_keep_owner_then_switch_on_first_solo_frame(self):
        lock = self.acquired()
        for i in range(10):
            owner = i % 2
            frame = [hand(owner, .405 + .004*i), hand(1-owner, .74)]
            self.assertEqual(lock.select(sorted(frame, key=lambda p: p.index), 2, .06+.02*i), owner)
        original = lock.target.visual_track
        self.assertEqual(lock.select([hand(0, .74)], 1, .26), 0)
        self.assertTrue(lock.reacquired)
        self.assertIsNone(lock.other)
        self.assertFalse(lock.allow_bridge)
        self.assertIsNot(lock.target.visual_track, original)
        replacement = lock.target.visual_track
        self.assertEqual(lock.select([hand(0, .74)], 1, .28), 0)
        self.assertFalse(lock.reacquired)
        self.assertIs(lock.target.visual_track, replacement)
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

    def test_border_return_accepts_first_measured_solo_regardless_of_identity(self):
        # The RGB trajectory reaches the top border after the last usable depth.
        # Depth resumes only after the palm has travelled back across the image.
        for case in ('owner', 'wrong_side', 'wrong_edge', 'different_texture', 'two_hands', 'too_late'):
            with self.subTest(case=case):
                lock, gate = PalmIdentity(), PalmContinuity()
                def palm_at(x, y, span, z, side='Left'):
                    p = Palm(0, np.array([x, y]), span, side, z)
                    p.texture = np.array([1., 0.])
                    return p

                for i, y in enumerate((.35, .29, .23, .17, .11)):
                    p = palm_at(.4, y, .18, .25)
                    t = .05 * i
                    lock.select([p], 1, t)
                    gate.observe(np.array([0., y, .25]), p, None, i, t, np.zeros(3), fresh=i < 3)
                owner_token = gate.palm.visual_track
                lock.select([], 0, .25)
                lock.select([], 0, .82)
                t = 1.51 if case == 'too_late' else .88
                for i, y in enumerate((.05, .11, .17, .23, .29, .35, .41)):
                    depth = min(.5, .26 + .06 * i)
                    p = palm_at(.75 if case == 'wrong_edge' else .4, y, .045 / depth, depth,
                                side='Right' if case == 'wrong_side' else 'Left')
                    p.texture = np.array([0., 1.]) if case == 'different_texture' else None
                    palms = [p, hand(1, .78)] if case == 'two_hands' and i == 2 else [p]
                    selected = lock.select(palms, len(palms), t + .05 * i)
                    self.assertIsNot(p.visual_track, owner_token)
                    if case != 'owner' and (case != 'two_hands' or i >= 2):
                        self.assertIsNone(p.returned_from)
                    if i >= 4:
                        point = np.array([.18, y, .5])
                        accepted = gate.observe(point, p if selected is not None else None, lock.other,
                                                10 + i, t + .05 * i, np.zeros(3), fresh=True)
                        self.assertTrue(accepted)
                        self.assertEqual(gate.resumed, i == 4)
                        self.assertIs(gate.palm, p)
                        np.testing.assert_array_equal(gate.reference, point)

    def test_radial_reacquisition_requires_corroborating_scale_and_measured_frames(self):
        for case in ('owner', 'unchanged_span', 'new_track', 'centre_depth_conflict'):
            with self.subTest(case=case):
                gate = PalmContinuity()
                anchor = hand(0, .30, z=.65)
                anchor.visual_track = object()
                gate.observe(np.array([0., 0., .65]), anchor, None, 1, 0., np.zeros(3), fresh=True)
                for i in range(3):
                    p = hand(0, .31, z=.62 if case == 'centre_depth_conflict' else .39)
                    p.span = .12 if case == 'unchanged_span' else .20
                    p.visual_track = object() if case == 'new_track' else anchor.visual_track
                    accepted = gate.observe(np.array([.005, 0., .39]), p, None, i+2,
                                            .4 + i*.04, np.zeros(3), fresh=True)
                    self.assertEqual(accepted, case == 'owner' and i == 2)
                self.assertEqual(gate.resumed, case == 'owner')

    def test_solo_depth_step_does_not_wait_for_confirmation_or_repeat_updates(self):
        for dz in (.061, .07, -.07, .095):
            with self.subTest(dz=dz):
                gate, lock = PalmContinuity(), PalmIdentity()
                for i in range(10):
                    z = .35 if i < 6 else .35 + dz
                    palm = hand(0, .5, z=z)
                    palm.span = .06 / z
                    t = i * .04
                    lock.select([palm], 1, t)
                    for tick in range(3):
                        accepted = gate.observe(np.array([0., 0., z]), palm, None,
                                                i, t, np.zeros(3), fresh=True)
                        self.assertTrue(accepted)
                        self.assertEqual(gate.reference[2], z)
                        self.assertFalse(gate.blocked or gate.holding)
                        if tick:
                            self.assertFalse(gate.resumed or gate.solo_acquired)
                        self.assertTrue(gate.permits_pinch(palm, fresh=True, rejected=False))

    def test_single_measured_palm_does_not_need_previous_appearance_or_scale(self):
        for case in ('side', 'same_span', 'texture', 'interior_depth', 'broken', 'inferred', 'alternating'):
            with self.subTest(case=case):
                gate, lock = PalmContinuity(), PalmIdentity()
                for i in range(12):
                    z = .35 if i < 5 else .28 if case == 'alternating' and i % 2 else .42
                    palm = hand(0, .5, z=z)
                    palm.span = .06 / (.35 if case == 'same_span' else z)
                    palm.texture = np.array([0., 1.]) if i >= 5 and case == 'texture' else np.array([1., 0.])
                    if i >= 5:
                        if case == 'side':
                            palm.side = 'Left'
                        if case == 'inferred':
                            palm.side = ''
                        if case == 'interior_depth':
                            palm.depth = 0.
                    t = i * .04
                    self.assertEqual(lock.select([palm], 1, t), 0)
                    if i >= 5 and case == 'broken':
                        palm.visual_track = object()
                    point = np.array([0., 0., z])
                    self.assertTrue(gate.observe(point, palm, None, i, t, np.zeros(3), fresh=True))
                    self.assertIs(gate.palm, palm)
                    self.assertTrue(gate.permits_pinch(palm, fresh=True, rejected=False))
                    np.testing.assert_array_equal(gate.reference, point)

    def test_short_sweep_gap_switches_to_any_sole_hand_on_the_first_frame(self):
        for case in ('turn', 'recent_pair', 'stationary', 'wrong_way', 'texture', 'different_size'):
            with self.subTest(case=case):
                gate, lock = PalmContinuity(), PalmIdentity()
                for i in range(6):
                    palm = hand(0, .2 + .05*i)
                    palm.texture = np.array([1., 0.])
                    pair = case == 'recent_pair' and i == 5
                    lock.select([palm, hand(1, .9)] if pair else [palm], 2 if pair else 1, .04*i)
                    point = np.array([(palm.xy[0]-.5)*.65, 0., .4])
                    self.assertTrue(gate.observe(point, palm, lock.other, i, .04*i, np.zeros(3), fresh=True))
                lock.select([], 0, .24)
                gate.observe(None, None, None, 5, .24, np.zeros(3), fresh=False)
                for k in range(3):
                    t = .36 + k*.04
                    p = hand(0, .25 if case == 'wrong_way' else .65)
                    p.xy[1] += 0. if case == 'stationary' else .025*k
                    if case == 'different_size':
                        p.span *= 1.4
                    p.texture = np.array([0., 1.]) if case == 'texture' else np.array([1., 0.])
                    self.assertEqual(lock.select([p], 1, t), 0)
                    point = np.r_[(p.xy-[.5,.4])*.65, .4]
                    accepted = gate.observe(point, p, lock.other, 6+k, t, np.zeros(3), fresh=True)
                    self.assertTrue(accepted)
                    self.assertEqual(gate.resumed, k == 0)
                    self.assertIs(gate.palm, p)
                    self.assertIsNone(gate.recovery_palm)

    def test_blocked_track_times_out_even_with_repeated_and_interleaved_gaps(self):
        gate = PalmContinuity()
        anchor = hand(0, .3)
        self.assertTrue(gate.observe(np.array([0., 0., .4]), anchor, None, 1, 1., np.zeros(3), fresh=True))
        for i in range(2, 10):
            t = 1. + .04*(i-1)
            self.assertFalse(gate.observe(np.array([.25, 0., .4]), hand(0, .8), None, i, t,
                                          np.zeros(3), fresh=i % 2 == 0))
            gate.expire_blocked(t, .30)
            self.assertEqual(gate.holding, i == 9)
        self.assertTrue(gate.blocked)
        self.assertIs(gate.palm, anchor)
        self.assertFalse(gate.permits_pinch(anchor, fresh=True, rejected=False))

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

    def test_unresolved_pair_stops_even_without_depth_and_cannot_vote_itself_back(self):
        gate = PalmContinuity()
        owner, other = hand(0, .40), hand(1, .41)
        owner.visual_track, other.visual_track = object(), object()
        owner.texture = other.texture = np.array([1., 0.])
        point, velocity = np.array([0., 0., .4]), np.zeros(3)
        for i in range(5):
            gate.observe(point, owner, None, i, .04*i, velocity, fresh=True)
        pair = (owner, other)
        self.assertFalse(gate.observe(None, None, None, 4, .20, velocity, fresh=False, ambiguous_palms=pair))
        self.assertTrue(gate.holding)
        for i in range(6, 16):
            self.assertFalse(gate.observe(point, other, None, i, .04*i, velocity, fresh=True))
            self.assertFalse(gate.permits_pinch(other, fresh=True, rejected=True))
            self.assertIs(gate.palm, owner)

    def test_occlusion_and_repeated_switches_do_not_lock_to_previous_side(self):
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
        original = gate.palm
        self.assertFalse(measure(.80, 'Right', .12, fresh=False))
        self.assertIs(gate.palm, original)
        self.assertTrue(measure(.80, 'Right', .12))
        self.assertTrue(gate.resumed)
        self.assertFalse(gate.permits_pinch(original, fresh=True, rejected=False))
        for i in range(1, 150):
            self.assertTrue(measure(.80 - i * .001, 'Right', .12))
            self.assertFalse(gate.holding or gate.resumed)
        self.assertTrue(measure(.42, 'Left', .13))
        self.assertTrue(gate.resumed)
        self.assertFalse(gate.holding)
        self.assertEqual(gate.owner_side, 'Left')

    def test_unknown_detection_count_does_not_bypass_texture_confirmation(self):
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

    def test_new_solo_becomes_the_target_even_when_the_first_hand_comes_back(self):
        lock = self.acquired()
        self.assertEqual(lock.select([hand(0, .40), hand(1, .62, 'Left')], 2, .08), 0)
        self.assertEqual(lock.select([hand(0, .62, 'Left')], 1, .12), 0)
        self.assertTrue(lock.reacquired)
        switched = lock.target.visual_track
        self.assertEqual(lock.select([hand(0, .40), hand(1, .62, 'Left')], 2, .16), 1)
        self.assertIs(lock.target.visual_track, switched)
        self.assertIsNone(lock.select([], 1, .20))
        self.assertEqual(lock.state, 'no_valid_palm')
        self.assertEqual(lock.select([hand(0, .4)], 1, .24), 0)
        self.assertIsNone(lock.other)
        self.assertIsNot(lock.target.visual_track, switched)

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
        self.assertTrue(lock.reacquired)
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
