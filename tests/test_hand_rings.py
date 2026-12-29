"""Angular thresholds and observation continuity, independent of hardware."""
import math
import unittest

import numpy as np

from robot_follow.control.hand_rings import (HandRings, smooth_chase, webcam_focal_px,
                                             wrist_orientation_weight)


class HandRingTests(unittest.TestCase):
    def setUp(self):
        self.rings = HandRings()
        self.track = object()

    def observe(self, degrees, seq, stamp):
        tangent = math.tan(math.radians(degrees))
        self.rings.update((tangent, 0.), self.track, seq, stamp)

    def start(self):
        for seq in range(7):
            self.observe(3.2, seq, seq * .05)
        self.assertTrue(self.rings.tracking)

    def test_confirm_distinct_frames_and_stop_inside_inner_ring(self):
        self.observe(3.2, 0, 0.)
        for i in range(1, 35):
            self.observe(3.2, 0, i * .01)
        self.assertEqual(self.rings.mode, 'confirming')
        self.assertFalse(self.rings.correction().any())
        for seq in range(1, 5):
            self.observe(3.2, seq, seq * .06)
        self.assertFalse(self.rings.tracking)
        self.observe(3.2, 5, .3)
        self.assertTrue(self.rings.tracking)
        self.observe(1.2, 6, .35)
        self.assertTrue(self.rings.tracking)
        self.observe(.74, 7, .4)
        self.assertEqual(self.rings.mode, 'standby')
        for seq in range(8, 18):
            self.observe(2.9, seq, seq * .05)
        self.assertFalse(self.rings.tracking)

    def test_loss_stops_output_and_only_same_recent_hand_can_resume(self):
        self.start()
        self.rings.miss(.33)
        self.assertFalse(self.rings.correction().any())
        self.observe(2., 7, .38)
        self.assertTrue(self.rings.tracking)
        self.rings.miss(.42)
        self.track = object()
        self.observe(2., 8, .46)
        self.assertFalse(self.rings.tracking)

    def test_long_gap_and_jump_require_new_confirmation(self):
        self.start()
        self.observe(4., 7, .45)
        self.assertEqual(self.rings.mode, 'confirming')
        for seq in range(8, 14):
            self.observe(4., seq, .45 + (seq - 7) * .05)
        self.assertTrue(self.rings.tracking)
        self.observe(-6., 14, .8)
        self.assertEqual(self.rings.mode, 'confirming')
        self.rings.miss(.81)
        self.assertEqual(self.rings.mode, 'standby')

    def test_webcam_diagonal_uses_radial_angle(self):
        focal = webcam_focal_px(640)
        # At a nominal 60° HFOV, a 22 px offset on each axis is outside
        # the 3° circle even though neither component alone is outside.
        for seq in range(7):
            self.rings.update(np.array([22., -22.]) / focal, self.track, seq, seq * .05)
        np.testing.assert_allclose(self.rings.correction() * focal, [22., -22.])
        self.rings.update([np.nan, 0.], self.track, 7, .35)
        self.assertFalse(self.rings.tracking)

    def test_clear_offset_can_start_after_three_real_frames(self):
        self.observe(7., 1, 1.)
        self.observe(7., 2, 1.035)
        self.observe(7., 2, 1.07)
        self.assertFalse(self.rings.tracking)
        self.observe(7., 3, 1.07)
        self.assertTrue(self.rings.tracking)
        self.observe(.6, 4, 1.11)
        self.assertFalse(self.rings.tracking)

    def test_depth_start_uses_only_current_position_and_no_old_velocity(self):
        window = tuple((self.track, t, (x * .5, 0., .5))
                       for t, x in [(1., .11), (1.035, .13), (1.07, .15)])
        self.rings.update((.15, 0.), self.track, 1, 1.07, depth_window=window)
        self.assertTrue(self.rings.tracking)
        np.testing.assert_allclose(self.rings.correction(), [.15, 0.])
        self.assertEqual(self.rings.outward_rate, 0.)

    def test_depth_start_rejects_stale_repeated_switched_or_misaligned_votes(self):
        point = (.075, 0., .5)
        for first in [(self.track, .8, point), (self.track, 1.035, point),
                      (object(), 1., point), (self.track, 1., (-.075, 0., .5)),
                      (self.track, 1., (.01, 0., .5)), (self.track, 1., (0., 0., 0.))]:
            self.rings.reset()
            window = (first, (self.track, 1.035, point), (self.track, 1.07, point))
            self.rings.update((.15, 0.), self.track, 1, 1.07, depth_window=window)
            self.assertFalse(self.rings.tracking)

    def test_bearings_cannot_advance_publication_or_cross_a_depth_restart(self):
        from robot_follow.perception.depth import DepthGate
        from robot_follow.perception.palm_identity import Palm
        from robot_follow.runtime.observation import TargetObservation

        gate = DepthGate(desired_depth=.5, max_jump=.08, max_step=.05,
                         freeze_seconds=.3, depth_filter=lambda z: z)
        obs = TargetObservation()
        palm = Palm(0, np.array([.6, .3]), .1, 'Right', .5, visual_track=self.track, solo=True)
        track = dict(u=.15, v=0., lost=0, measured_palm=palm)
        for i, depth in enumerate([.35, .35, .5, .5, .5, .5, .5]):
            now = 1. + .035 * i
            track['measured_point'] = (.15 * depth, 0., depth)
            gate.update(track, depth, lambda u, v, z: (u*z, v*z, z), now)
            obs.publish(track, observed_at=now, arrived_at=now, published_at=now, hardware_time=False)
            if i == 2:
                self.assertEqual(len(obs.depth_window), 1)
            if i < 6:
                self.assertFalse(obs.visible)
                self.assertEqual(obs.sequence, 0)
        self.assertTrue(obs.visible)
        self.assertEqual(obs.sequence, 1)
        self.assertEqual(len(obs.depth_window), 3)
        obs.publish(None, observed_at=2., arrived_at=2., published_at=2., hardware_time=False)
        self.assertFalse(obs.depth_window)

    def test_wrist_follows_same_target_through_reordered_detections(self):
        from robot_follow.control.servo import _wrist_target
        from robot_follow.perception.palm_identity import Palm, PalmIdentity

        identity = PalmIdentity()
        for seq in range(7):
            hands = [Palm(0, np.array([.60, .30]), .12, 'Right', .49)]
            if 2 <= seq <= 5:
                hands.append(Palm(1, np.array([.08, .39]), .06, 'Right', .96))
                if seq % 2:
                    hands.reverse()
                    for i, hand in enumerate(hands):
                        hand.index = i
            identity.keep_owner = seq > 0
            index = identity.select(hands, len(hands), seq * .04)
            self.assertIsNotNone(index)
            palm = hands[index]
            self.assertEqual(palm.depth, .49)
            self.assertTrue(_wrist_target(palm, identity.other, identity.ambiguous_palms))
            self.rings.update((.15, 0.), palm.visual_track, seq, seq * .04)
            if seq >= 2:
                self.assertTrue(self.rings.tracking)
        self.assertFalse(palm.uncontested)  # No extra wait on the wrist path.

    def test_changing_direction_drops_lead_without_stopping_follow(self):
        for seq, degrees in enumerate((6., 8., 10.)):
            self.observe(degrees, seq, seq * .04)
        self.assertGreater(self.rings.outward_rate, 0.)
        self.rings.update((math.tan(math.radians(10.)), .03), self.track, 3, .12)
        self.assertTrue(self.rings.tracking)
        self.assertEqual(self.rings.outward_rate, 0.)
        self.assertGreater(self.rings.correction()[1], 0.)

    def test_vertical_edge_gets_priority_sooner(self):
        self.rings.update((.2, 0.), self.track, 1, .04, frame_xy=(.84, .5))
        horizontal = self.rings.edge
        self.rings.reset()
        self.rings.update((0., -.2), self.track, 2, .08, frame_xy=(.5, .16))
        self.assertGreater(self.rings.edge, horizontal)

    def test_measured_crossing_does_not_leave_a_target_on_the_old_side(self):
        self.start()
        self.observe(-2., 7, .34)
        self.assertLess(self.rings.correction()[0], 0.)

    def test_small_offset_and_inconsistent_direction_do_not_fast_start(self):
        for seq in range(4):
            self.observe(4.5, seq, seq * .04)
        self.assertEqual(self.rings.mode, 'confirming')
        self.rings.reset()
        for seq in range(4):
            xy = (.105, 0.) if seq % 2 == 0 else (0., .105)
            self.rings.update(xy, self.track, seq, seq * .04)
        self.assertFalse(self.rings.tracking)

    def test_wrist_outward_travel_has_bounded_lead_and_releases_on_return(self):
        for seq, degrees in enumerate((14., 17., 20.)):
            tangent = math.tan(math.radians(degrees))
            self.rings.update((0., tangent), self.track, seq, seq * .04, frame_xy=(.5, .96))
        self.assertTrue(self.rings.tracking)
        corrected = self.rings.wrist_error(.48, .4, .014, .11, chase=1.)
        base = self.rings.correction()[1] * .48
        self.assertGreater(corrected[1], base)
        self.assertLessEqual(corrected[1], base + .03)
        self.assertAlmostEqual(self.rings.wrist_error(.48, .4, .014, .11, chase=0.)[1], base)
        self.assertEqual(corrected[2], 0.)  # Keep the wider view while recentering.
        self.assertLess(self.rings.wrist_error(.32, .4, .014, .11, chase=1.)[2], 0.)
        self.rings.update((0., .30), self.track, 3, .12, frame_xy=(.5, .88))
        self.assertEqual(self.rings.outward_rate, 0.)
        self.assertFalse(self.rings.wrist_error(.48, .4, .014, .26, chase=1.).any())
        self.rings.miss(.27)
        self.assertFalse(self.rings.tracking)

    def test_high_speed_profile_reaches_full_response_earlier_without_skipping_confirmation(self):
        feedback = dict(time=.08, actual=np.zeros(6), command=np.zeros(6))
        for seq in range(2):
            self.observe(7.2, seq, seq * .04)
            self.assertEqual(self.rings.chase_weight(.70, feedback, .11), 0.)
        self.observe(7.2, 2, .08)
        self.assertLess(self.rings.chase_weight(.40, feedback, .11), 1.)
        self.assertEqual(self.rings.chase_weight(.70, feedback, .11), 1.)
        feedback['actual'][0] = .18
        self.assertEqual(self.rings.chase_weight(.70, feedback, .11), 0.)

    def test_extra_acceleration_needs_fresh_close_feedback_and_speed_budget(self):
        for seq in range(3):
            self.observe(12., seq, seq * .04)
        feedback = dict(time=.08, actual=np.zeros(6), command=np.zeros(6))
        self.assertEqual(self.rings.chase_weight(.30, feedback, .11), 1.)
        self.assertEqual(self.rings.chase_weight(.10, feedback, .11), 0.)
        self.assertEqual(self.rings.chase_weight(.30, dict(feedback, time=-.1), .11), 0.)
        feedback['actual'][3] = .18
        self.assertEqual(self.rings.chase_weight(.30, feedback, .11), 0.)

    def test_chase_recovery_uses_elapsed_time_and_never_delays_a_reduction(self):
        first = smooth_chase(0., 1., .005)
        self.assertGreater(first, 0.)
        self.assertLess(first, .25)
        self.assertAlmostEqual(smooth_chase(first, 1., .005), smooth_chase(0., 1., .010))
        self.assertEqual(smooth_chase(first, .1, .005), .1)
        self.assertEqual(smooth_chase(1., 0., .005), 0.)

    def test_wrist_orientation_correction_fades_in_above_deadband(self):
        for degrees, weight in [(1.9, 0.), (2., 0.), (2.25, .5), (2.5, 1.), (3., 1.)]:
            self.assertAlmostEqual(wrist_orientation_weight(math.radians(degrees),
                                                           math.radians(2.)), weight)
        self.assertEqual(wrist_orientation_weight(math.radians(.1), 0.), 1.)
