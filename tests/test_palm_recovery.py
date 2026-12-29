"""Gemini 305 single-hand takeover and multi-hand recovery regression tests."""
import unittest

import numpy as np

from robot_follow.control.palm_continuity import PalmContinuity
from robot_follow.perception.palm_identity import Palm, PalmIdentity


def palm(x, token, *, side='Left', z=.35, span=.12, clean=True, texture=None):
    return Palm(0, np.array([x, .375]), span, side, z, visual_track=token,
                uncontested=clean, solo=True, texture=texture)


def point(x, z=.35):
    return np.array([(x - .5) * z * 1.73, 0., z])


def measure(gate, p, t):
    return gate.observe(point(p.xy[0], p.depth), p, None, round(t*1000), t, np.zeros(3), fresh=True)


class PalmRecoveryTests(unittest.TestCase):
    def test_single_flag_counts_unusable_second_detection(self):
        lock = PalmIdentity()
        original = palm(.3, None)
        lock.select([original], 1, .01)
        second = palm(.3, None)
        lock.select([second], 2, .05)
        self.assertFalse(second.solo)
        third = palm(.3, None, clean=False)
        lock.select([third], 1, .09)
        self.assertTrue(third.solo)
        self.assertFalse(third.uncontested)

    def test_sole_hand_takes_over_after_any_overlap_without_identity_votes(self):
        for case in ('opposite', 'unlabelled', 'inferred', 'same_track', 'lookalike',
                     'new_texture', 'different_size', 'different_depth', 'long_gap', 'still'):
            with self.subTest(case=case):
                gate, token = PalmContinuity(), object()
                view, other_view = np.eye(2)
                for i in range(8):
                    owner = palm(.20 + i*.02, token, texture=view)
                    self.assertTrue(measure(gate, owner, .04*i))
                competitor = palm(.345, None, side='Left' if case == 'lookalike' else 'Right',
                                  texture=view if case == 'lookalike' else other_view)
                for i in range(3):
                    self.assertFalse(gate.observe(None, None, None, 280, .32+i*.04, np.zeros(3),
                                                  fresh=False, ambiguous_palms=(owner, competitor)))
                    self.assertTrue(gate.holding)
                    self.assertFalse(gate.permits_pinch(owner, fresh=False, rejected=True))
                after = palm(.34 if case == 'still' else .8, token if case == 'same_track' else object(),
                             side={'opposite': 'Right', 'unlabelled': ''}.get(case, 'Left'),
                             clean=False, texture=other_view if case == 'new_texture' else view,
                             span=.22 if case == 'different_size' else .12,
                             z=.55 if case == 'different_depth' else .35)
                after.inferred_side = case == 'inferred'
                t = 2.5 if case == 'long_gap' else .44
                self.assertTrue(measure(gate, after, t))
                self.assertTrue(gate.solo_acquired and gate.resumed)
                self.assertEqual(gate.decision, 'solo_acquired')
                self.assertFalse(gate.holding or gate.blocked or gate.identity_conflict)
                self.assertFalse(gate.matches or gate.rejected or gate.match_count)
                self.assertIsNone(gate.recovery_palm)
                self.assertIsNone(gate.rival_track)
                self.assertIs(gate.palm, after)
                self.assertTrue(gate.permits_pinch(after, fresh=True, rejected=False))
                self.assertFalse(gate.permits_pinch(owner, fresh=True, rejected=False))
                np.testing.assert_array_equal(gate.reference, point(after.xy[0], after.depth))
                # Repeating a servo tick must not restart the velocity filter.
                for _ in range(3):
                    self.assertTrue(measure(gate, after, t))
                    self.assertFalse(gate.solo_acquired or gate.resumed)
                    self.assertEqual(len(gate.return_samples), 1)

    def test_estimated_or_repeated_frame_cannot_transfer_control(self):
        for case in ('stale', 'flow', 'missing_depth', 'frozen', 'repeated'):
            with self.subTest(case=case):
                gate = PalmContinuity()
                owner, new = palm(.25, object()), palm(.7, object(), side='Right')
                self.assertTrue(measure(gate, owner, .04))
                self.assertFalse(gate.observe(None, None, None, 40, .08, np.zeros(3),
                                              fresh=False, ambiguous_palms=(owner, new)))
                self.assertFalse(gate.observe(None if case == 'missing_depth' else point(.7),
                                              new, None, 40 if case == 'repeated' else 120,
                                              .12, np.zeros(3), fresh=case not in ('frozen', 'missing_depth'),
                                              stale=case == 'stale', flow=case == 'flow'))
                self.assertTrue(gate.holding)
                self.assertIs(gate.palm, owner)
                self.assertFalse(gate.permits_pinch(new, fresh=False, rejected=True))
                self.assertTrue(measure(gate, new, .16))
                self.assertIs(gate.palm, new)
                self.assertFalse(gate.holding)

    def test_invalid_coordinates_never_acquire_a_new_target(self):
        gate = PalmContinuity()
        owner, other = palm(.25, object()), palm(.7, object())
        self.assertTrue(measure(gate, owner, .04))
        for i, xyz in enumerate((None, np.array([.1, .2]), point(.7, 0.), point(.7, -.1),
                                 point(.7, np.nan), np.array([np.inf, 0., .35])), 1):
            self.assertFalse(gate.observe(xyz, other, None, 40+i, .04+i*.01, np.zeros(3), fresh=True))
            self.assertIs(gate.palm, owner)
            self.assertFalse(gate.solo_acquired)
        self.assertTrue(measure(gate, other, .12))
        self.assertTrue(gate.solo_acquired)

    def test_position_jump_on_same_visual_track_drops_previous_motion_history(self):
        gate, token = PalmContinuity(), object()
        for i in range(8):
            self.assertTrue(measure(gate, palm(.25 + .01*i, token), i*.04))
        self.assertTrue(gate.history)
        next_palm = palm(.44, token)
        self.assertTrue(measure(gate, next_palm, .32))
        self.assertTrue(gate.solo_acquired)
        self.assertFalse(gate.history or gate.holding)
        np.testing.assert_array_equal(gate.reference, point(.44))
        self.assertTrue(measure(gate, palm(.45, token), .36))
        self.assertFalse(gate.solo_acquired)

    def test_single_approach_resumes_after_missed_frames_and_settles(self):
        from tools.compare_ibvs import Scenario, run

        for offset in (.07, .12, -.15):
            with self.subTest(offset=offset):
                def path(t):
                    return np.column_stack((offset * (t >= .4), np.zeros_like(t)))

                rows = []
                t, _, q, v = run(Scenario(transport=.04), path=path, diagnostics=rows,
                                 missing_frames=(16, 17, 18))
                first = next(row for row in rows if row['identity_decision'] == 'solo_acquired')
                self.assertGreater(first['qd_cmd_rad_s_1'] * offset, 0.)
                self.assertTrue(all(r['joint_speed'] == 0. for r in rows[60:72]))
                self.assertGreater(rows[72]['qd_cmd_rad_s_1'] * offset, 0.)
                self.assertLess(abs(q[-1, 0] - offset), .03)
                self.assertLessEqual(np.max(np.abs(v[:, 0])), .4)
                np.testing.assert_allclose(v[t > 2.5], 0.)

    def test_single_detection_is_required_even_if_only_one_depth_is_usable(self):
        gate, lock = PalmContinuity(), PalmIdentity()
        owner = palm(.4, None)
        lock.select([owner], 1, .04)
        self.assertTrue(measure(gate, owner, .04))
        pair = (palm(.40, None), palm(.41, None, z=0.))
        self.assertIsNone(lock.select(pair, 2, .08))
        self.assertFalse(gate.observe(None, None, None, 40, .08, np.zeros(3), fresh=False,
                                      ambiguous_palms=lock.ambiguous_palms))
        partial = palm(.41, None)
        self.assertEqual(lock.select([partial], 2, .12), 0)
        self.assertFalse(partial.solo)
        self.assertFalse(measure(gate, partial, .12))
        self.assertTrue(gate.holding)
        solo = palm(.41, None)
        self.assertEqual(lock.select([solo], 1, .16), 0)
        self.assertTrue(measure(gate, solo, .16))
        self.assertTrue(gate.resumed)
        self.assertFalse(gate.holding)

    def test_depth_motion_is_estimated_after_immediate_release(self):
        for step in (0., .001, .011):
            gate = PalmContinuity()
            token = object()
            self.assertTrue(measure(gate, palm(.5, token), .01))
            gate.holding = gate.blocked = True
            for i in range(3):
                self.assertTrue(measure(gate, palm(.5, token), .05+.04*i))
                self.assertEqual(gate.resumed, i == 0)
                self.assertFalse(gate.holding)
            self.assertFalse(gate.return_moving)
            for i in (1, 2):
                self.assertTrue(measure(gate, palm(.5, token, z=.35+step*i), .13+.04*i))
            self.assertEqual(gate.return_moving, step == .011)
            self.assertTrue(measure(gate, palm(.5, token, z=.35+step*2), .36))
            self.assertFalse(gate.return_moving)

    def test_ambiguous_timestamp_does_not_refresh_last_valid_measurement(self):
        from robot_follow.runtime.observation import TargetObservation
        obs = TargetObservation()
        obs.publish(dict(lost=0, x3d=0., y3d=0., z3d=.35), observed_at=1.,
                    arrived_at=1., published_at=1., hardware_time=False)
        obs.publish(None, observed_at=1.04, arrived_at=1.04, published_at=1.06,
                    hardware_time=False, ambiguous_palms=(palm(.51, None), palm(.52, None)))
        self.assertEqual(obs.ambiguous_at, 1.04)
        self.assertEqual(obs.observed_at, 1.)
        self.assertEqual(obs.sequence, 1)
        self.assertFalse(obs.visible)
        obs.publish(None, observed_at=1.08, arrived_at=1.08, published_at=1.09, hardware_time=False)
        self.assertEqual(obs.ambiguous_at, 0.)

    def test_isolated_side_flip_keeps_motion_but_new_solo_track_owns_pinch(self):
        gate, original, after = PalmContinuity(), object(), object()
        for i in range(8):
            self.assertTrue(measure(gate, palm(.32, original), i*.04))
        self.assertTrue(measure(gate, palm(.32, original, side='Right'), .32))
        self.assertEqual(gate.owner_side, 'Left')
        self.assertFalse(gate.solo_acquired)
        replacement = palm(.65, after, side='Right')
        self.assertTrue(measure(gate, replacement, .36))
        self.assertEqual(gate.owner_side, 'Right')
        self.assertTrue(gate.permits_pinch(replacement, fresh=True, rejected=False))
        self.assertFalse(gate.permits_pinch(palm(.32, original), fresh=False, rejected=False))
        self.assertFalse(gate.history or gate.owner_views)
        gate.reset()
        self.assertIsNone(gate.recovery_palm)
        self.assertFalse(gate.owner_side)

    def test_owner_beside_tracked_rival_after_foreshortening(self):
        gate, lock = PalmContinuity(), PalmIdentity()
        for i in range(10):
            p = palm(.35, None, span=.08 if i == 9 else .12)
            lock.select([p], 1, i*.04)
            self.assertTrue(measure(gate, p, i*.04))
        # A depthless RGB detection alone cannot acquire the servo. While
        # two hands are visible the selected rival is still checked.
        lock.select([palm(.8, None, side='Right', z=0.)], 1, .38)
        for i in range(10, 18):
            rival, other = palm(.8, None, side='Right'), palm(.1, None)
            other.index = 1
            self.assertEqual(lock.select([rival, other], 2, i*.04), 0)
            self.assertFalse(gate.observe(point(.8), rival, other, i, .04*i, np.zeros(3), fresh=True))
        self.assertTrue(gate.holding)
        self.assertIs(gate.rival_track, rival.visual_track)
        for i in range(18, 21):
            lock.recovery_palm = gate.recovery_palm
            lock.recovery_rival = gate.rival_track
            owner, rival = palm(.4, None), palm(.8, None, side='Right')
            rival.index = 1
            self.assertEqual(lock.select([rival, owner], 2, i*.04), 0)
            self.assertIs(owner.excluded_track, gate.rival_track)
            accepted = gate.observe(point(.4), owner, rival, i, .04*i, np.zeros(3), fresh=True)
            self.assertEqual(accepted, i == 20)
            self.assertFalse(gate.permits_pinch(rival, fresh=True, rejected=False))
        self.assertTrue(gate.resumed)
        self.assertIsNone(gate.recovery_palm)

    def test_pair_recovery_needs_a_known_separate_hand_and_a_measured_owner_path(self):
        for case in ('owner', 'opposite', 'unknown', 'single', 'unseen', 'crossing', 'late',
                     'depth', 'texture', 'moved', 'relabelled', 'second_conflict', 'stale'):
            with self.subTest(case=case):
                gate, original, after = PalmContinuity(), object(), object()
                for i in range(20):
                    owner = palm(.25 + .02*i, original, span=.075 if i == 19 else .12)
                    owner.solo = owner.uncontested = False
                    other = None if case == 'unseen' else palm(.92, None, side='', z=.62)
                    self.assertTrue(gate.observe(point(owner.xy[0]), owner, other, i, i*.04,
                                                 np.zeros(3), fresh=True))
                a, b = palm(.64, None), palm(.65, None)
                if case == 'crossing':
                    b.xy[0] = .78
                if case == 'opposite':
                    b.side = 'Right'
                if case == 'texture':
                    a.texture, b.texture = np.eye(2)
                for i in range(2):
                    pair = (a, palm(.79, None)) if case == 'second_conflict' and not i else (a, b)
                    self.assertFalse(gate.observe(None, None, None, 19, .80, np.zeros(3),
                                                  ambiguous_palms=pair, fresh=False))
                    self.assertTrue(gate.holding)
                for i in range(3):
                    owner = palm(.32, after, clean=False)
                    owner.solo = case == 'single' and i == 1
                    owner.xy[1] += .02*i
                    xyz = point(.32)
                    xyz[1] = .012*i
                    other = palm(.92, None, side='Right' if i else '', z=.62)
                    if i == 1:
                        if case == 'moved':
                            other.xy[0] = .72
                        if case == 'depth':
                            other.depth = .43
                        if case == 'relabelled':
                            other.side = 'Left'
                        if case == 'unknown':
                            other.side = ''
                    t = (2.5 if case == 'late' else 1.8) + i*.04
                    ok = gate.observe(xyz, owner, other, i + 20, t, np.zeros(3),
                                      fresh=case != 'stale' or i != 1)
                    self.assertEqual(ok, case == 'owner' and i == 2)
                    self.assertEqual(gate.permits_pinch(owner, fresh=True, rejected=not ok), ok)
                self.assertEqual(gate.resumed, case == 'owner')

    def test_servo_ageing_does_not_erase_or_duplicate_rgb_confirmation(self):
        for interruption in ('repeat', 'missing', 'gap'):
            with self.subTest(interruption=interruption):
                gate, original, after = PalmContinuity(), object(), object()
                self.assertTrue(measure(gate, palm(.3, original), .01))
                gate.holding = gate.blocked = True
                for i in range(3):
                    p = palm(.31, after)
                    p.solo = p.uncontested = False
                    t = .06 + .04*i + (.2 if interruption == 'gap' and i else 0.)
                    ok = measure(gate, p, t)
                    self.assertEqual(ok, interruption == 'repeat' and i == 2)
                    if i == 0:
                        for _ in range(4):
                            self.assertFalse(gate.observe(None, None, None, gate.sequence, t,
                                                          np.zeros(3), fresh=False,
                                                          stale=interruption != 'missing'))
                            self.assertTrue(gate.holding)
                            self.assertFalse(gate.permits_pinch(p, fresh=False, rejected=True))
