"""A measured palm keeps driving position feedback after its velocity settles."""
import unittest

import numpy as np

from robot_follow.control.palm_stop import PalmStopObserver
from tools.compare_ibvs import Scenario, run


class PalmStopTests(unittest.TestCase):
    def setUp(self):
        self.observer = PalmStopObserver()
        self.track = object()

    def sample(self, i, x, *, depth=.35):
        # Actual camera keeps translating even after the hand stops. Both
        # brackets are required to recover the exposure-time point.
        t = i * .04
        for stamp in (t - .01, t + .01):
            self.observer.record_pose(stamp, np.array([.25 * stamp, 0., 0.]),
                                      np.eye(3), np.eye(4))
        self.observer.update([x - .25 * t, 0., depth], self.track, i, t, True)

    def stop(self):
        for i in range(13):
            self.sample(i, .012 * min(i, 8))
        np.testing.assert_allclose(self.observer.anchor, [.096, 0., .35], atol=1e-9)

    def test_fixed_anchor_rejects_alternating_noise_then_releases(self):
        self.stop()
        for i in range(13, 21):
            self.sample(i, .096 + (-1)**i * .008, depth=.35 + (-1)**i * .006)
            self.assertIsNotNone(self.observer.anchor)
        self.sample(21, .116)
        self.observer.update([.10, 0., .35], self.track, 21, .84, False)
        self.assertIsNotNone(self.observer.anchor)
        self.sample(22, .134)
        self.assertIsNone(self.observer.anchor)

    def test_rest_tolerates_repeated_lateral_and_range_offsets(self):
        self.stop()
        for i, (dx, dz) in enumerate(((0., .018), (0., .023), (.014, 0.), (.016, 0.),
                                      (.003, .018), (.003, .020)), 13):
            self.sample(i, .096 + dx, depth=.35 + dz)
            np.testing.assert_allclose(self.observer.anchor, [.096, 0., .35], atol=1e-9)
        self.sample(19, .096, depth=.379)
        self.assertIsNone(self.observer.anchor)

    def test_fast_restart_across_biased_anchor(self):
        self.stop()
        self.sample(13, .096 - .006)
        self.sample(14, .096 + .004)
        self.assertIsNotNone(self.observer.anchor)
        self.sample(15, .096 + .014)
        self.assertIsNone(self.observer.anchor)

    def test_gradual_stop_with_noisy_depth_and_lateral_measurements(self):
        for i in range(30):
            noise = (-1)**i if i > 12 else 0.
            self.sample(i, .003 * min(i, 12) + .005 * noise, depth=.35 + .010 * noise)
            if i < 12:
                self.assertIsNone(self.observer.anchor)
            if i >= 21:
                self.assertIsNotNone(self.observer.anchor)

    def test_deceleration_to_a_slow_drag_never_latches(self):
        for rate in (.015, .025, .05):
            self.observer = PalmStopObserver()
            for i in range(36):
                self.sample(i, .012 * min(i, 9) + rate * .04 * max(0, i - 9))
                self.assertIsNone(self.observer.anchor, (rate, i))

    def test_arrival_offset_only_changes_the_pose_lookup(self):
        for i in range(21):
            t = i * .01
            self.observer.record_pose(t, np.array([.25*t, 0., 0.]), np.eye(3), np.eye(4))
        self.observer.update([.06, 0., .40], self.track, 1, .20, True, pose_delay_s=.04)
        stamp, world = self.observer.samples[-1]
        self.assertEqual(stamp, .20)
        np.testing.assert_allclose(world, [.10, 0., .40])
        self.assertTrue(self.observer.recent(.38))

    def test_closed_loop_noisy_stop_with_host_arrival_timestamps(self):
        def path(t):
            x = .30 * np.clip(t-.4, 0., .55) - .35 * np.clip(t-1.9, 0., .5)
            return np.column_stack((x, np.zeros_like(x)))

        rows = []
        t, _, position, velocity = run(Scenario(half=.36, lag=.04, noise=4., transport=.04),
                                       path=path, diagnostics=rows)
        still = (t > 1.4) & (t < 1.9)
        self.assertLess(np.ptp(position[still, 0]), .001)
        self.assertTrue(all(rows[i]['palm_stopped'] for i in np.flatnonzero(still)))
        self.assertLess(np.min(velocity[(t > 1.9) & (t < 2.1), 0]), -.015)

    def test_wrist_catchup_keeps_correcting_without_a_false_reverse(self):
        # Camera frames arrive 40 ms after exposure. A hand stopping ahead of
        # the wrist still moves rapidly across the image as the arm catches up.
        def path(t):
            y = .30 * np.clip(t-.4, 0., .55) - .30 * np.clip(t-1.65, 0., .5)
            return np.column_stack((np.zeros_like(y), y))

        rows = []
        t, hand, actual, v = run(Scenario(half=.36, lag=.08, transport=.04, axis=1),
                                 path=path, diagnostics=rows)
        stopped = (t >= .95) & (t < 1.65)
        self.assertGreater(np.max(v[stopped, 1]), .15)
        self.assertGreaterEqual(np.min(v[stopped, 1]), -.005)
        self.assertLess(abs(hand[160, 1] - actual[160, 1]), .03)
        self.assertLess(np.min(v[(t >= 1.65) & (t < 1.85), 1]), -.01)
        self.assertTrue(all(r['joint_speed'] > 0. for r in rows
                            if r['solo_follow'] and not r['in_deadband']))
        np.testing.assert_allclose(v[t > 3.05], 0.)

    def test_rounded_turns_do_not_latch_at_the_apex(self):
        for half in (.64, .85):
            def path(t):
                x = .05 * np.sin(np.pi * np.clip((t-.4) / half, 0., 5.))
                return np.column_stack((x, np.zeros_like(x)))

            rows = []
            case = Scenario(half=half, lag=.06, noise=2., amplitude=.05, transport=.04)
            t, _, _, velocity = run(case, path=path, diagnostics=rows)
            active = (t > .4 + .5 * half) & (t < .4 + 4.5 * half)
            self.assertFalse(any(rows[i]['palm_stopped'] for i in np.flatnonzero(active)))
            self.assertLess(np.min(velocity[active, 0]), -.05)
            self.assertGreater(np.max(velocity[active, 0]), .05)

    def test_camera_displacement_and_direct_reversal_do_not_latch(self):
        for i in range(30):
            self.sample(i, .012 * max(0, 8 - abs(i - 20)))
            self.assertIsNone(self.observer.anchor)

    def test_range_motion_is_not_a_stop(self):
        for i in range(16):
            self.sample(i, .012 * min(i, 8), depth=.35 + .012 * max(0, i - 8))
            self.assertIsNone(self.observer.anchor)

    def test_track_change_and_feedback_gap_discard_anchor(self):
        self.stop()
        self.track = object()
        self.sample(13, .096)
        self.assertIsNone(self.observer.anchor)
        self.observer = PalmStopObserver()
        self.stop()
        self.observer.record_pose(.65, np.zeros(3), np.eye(3), np.eye(4))
        self.assertIsNone(self.observer.anchor)

    def test_no_feedback_extrapolation_or_duplicate_samples(self):
        for i in range(12):
            self.observer.update([.01 * min(i, 5), 0., .35], self.track, i, i*.04, True)
        self.assertFalse(self.observer.samples)
        self.sample(11, .05)
        self.sample(12, .05)
        self.observer.update([.1, 0., .35], self.track, 12, .48, True)
        self.assertEqual(len(self.observer.samples), 2)

    def assert_solo_correction(self, rows):
        solo = [r for r in rows if r['solo_follow']]
        outside = [r for r in solo if not r['in_deadband']]
        self.assertTrue(any(r['palm_stopped'] and not r['ff_moving'] for r in outside))
        self.assertTrue(all(r['joint_speed'] > 0. for r in outside))
        self.assertFalse(any(r['stationary_joint_hold'] or r['hold_latch'] for r in solo))

    def test_short_loss_resumes_position_feedback_until_centred(self):
        def path(t):
            x = .30 * np.clip(t-.4, 0., .55)
            return np.column_stack((x, np.zeros_like(x)))

        rows = []
        t, hand, actual, velocity = run(Scenario(lag=.12), path=path, diagnostics=rows,
                                       missing_frames=(26, 35))
        self.assertGreater(np.max(velocity[t < .95, 0]), .15)
        self.assert_solo_correction(rows)
        for frame in (26, 35):
            lost = 4 * (frame-1)
            self.assertTrue(all(not r['solo_follow'] and r['joint_speed'] == 0.
                                for r in rows[lost:lost+4]))
            self.assertTrue(rows[lost+4]['solo_follow'])
        self.assertLess(abs(hand[-1, 0] - actual[-1, 0]), .03)
        np.testing.assert_allclose(velocity[t > 1.6], 0.)

    def test_move_stop_restart_without_countersteering(self):
        for axis in (0, 1):
            def path(t):
                xy = np.zeros((len(t), 2))
                xy[:, axis] = .30 * np.clip(t-.4, 0., .55) - .35 * np.clip(t-1.65, 0., .5)
                return xy

            rows = []
            t, hand, actual, velocity = run(Scenario(half=.36, lag=.08), path=path, diagnostics=rows)
            self.assertGreater(np.max(velocity[t < .95, axis]), .15)
            self.assertGreaterEqual(np.min(velocity[(t >= .95) & (t < 1.65), axis]), -.005)
            self.assert_solo_correction(rows)
            # The hand has stopped while the camera is still catching up.
            correcting = [r for r in rows[110:150] if r['palm_stopped'] and not r['in_deadband']]
            self.assertTrue(correcting)
            self.assertTrue(all(r[f'qd_cmd_rad_s_{axis+1}'] > 0. for r in correcting))
            settled = (t > 1.45) & (t < 1.65)
            np.testing.assert_allclose(velocity[settled], 0.)
            self.assertLess(abs(hand[160, axis] - actual[160, axis]), .03)
            self.assertTrue(all(rows[i]['palm_stopped'] for i in np.flatnonzero(settled)))
            self.assertLess(np.min(velocity[(t >= 1.65) & (t < 1.85), axis]), -.01)

    def test_slow_drag_crosses_deadband_and_stops_without_creep(self):
        for axis in (0, 1):
            def path(t):
                xy = np.zeros((len(t), 2))
                xy[:, axis] = .04 * np.clip(t-.4, 0., 1.8)
                return xy

            rows = []
            t, _, position, velocity = run(Scenario(noise=1.5, transport=.04),
                                           path=path, diagnostics=rows)
            during = (t >= 1.1) & (t < 2.2)
            self.assertGreater(position[-1, axis], .04)
            self.assertTrue(any(r['palm_moving_xy'] for r in rows))
            self.assertLess(np.count_nonzero(velocity[during, axis] == 0.), 10)
            self.assertFalse(any(rows[i]['stationary_joint_hold'] for i in np.flatnonzero(during)))
            np.testing.assert_allclose(velocity[t > 2.9], 0.)

    def test_noise_single_step_depth_and_camera_motion_do_not_start_a_sweep(self):
        for i in range(80):
            x = .015 if 20 <= i < 50 else 0.
            self.sample(i, x, depth=.35 + .001*i)
            self.assertFalse(self.observer.moving_xy)
        for i in range(80, 100):
            self.sample(i, .006 * (-1)**i)
            self.assertFalse(self.observer.moving_xy)

    def test_slow_drag_needs_fresh_frames_and_discards_old_evidence(self):
        for i in range(16):
            self.sample(i, .002*i)
        self.assertTrue(self.observer.moving_xy)
        self.observer.reset_trend()
        for i in range(16, 20):
            self.sample(i, .002*i)
            for _ in range(5):
                self.observer.update([.32, 0., .35], self.track, i, i*.04, True)
            self.assertFalse(self.observer.moving_xy)

    def test_slow_restart_requires_direction_and_never_drives_back_to_old_centre(self):
        for sign in (1., -1.):
            with self.subTest(sign=sign):
                def path(t):
                    x = .28*np.clip(t-.4, 0., .5) + sign*.04*np.clip(t-1.65, 0., 1.6)
                    return np.column_stack((x, np.zeros_like(t)))

                rows = []
                t, _, _, v = run(Scenario(half=.68, transport=.04, noise=1.5),
                                  path=path, diagnostics=rows)
                still = (t > 1.4) & (t < 1.65)
                np.testing.assert_allclose(v[still], 0.)
                self.assertTrue(all(rows[i]['palm_stopped'] for i in np.flatnonzero(still)))
                restart = (t > 1.65) & (t < 2.40)
                self.assertGreaterEqual(np.min(sign * v[restart, 0]), -.001)
                # On reversal the palm first travels back through the old
                # centring error. Test release separately from cruising speed.
                self.assertGreater(np.max(sign * v[restart, 0]), .005)
                self.assertGreater(np.mean(sign * v[(t > 2.65) & (t < 3.25), 0]), .02)
                self.assertFalse(any(rows[i]['palm_stopped'] for i in np.flatnonzero((t > 2.15) & (t < 3.25))))
                np.testing.assert_allclose(v[t > 3.95], 0.)

    def test_late_tick_needs_two_new_measurements_before_reusing_motion(self):
        for i in range(14):
            self.sample(i, .002*i)
        self.assertTrue(self.observer.moving_xy)
        self.observer.reset_trend(keep_samples=True)
        self.assertFalse(self.observer.moving_xy)
        self.sample(14, .028)
        self.assertFalse(self.observer.moving_xy)
        self.observer.update([.3, 0., .35], self.track, 14, .56, True)
        self.assertFalse(self.observer.moving_xy)
        self.sample(15, .03)
        self.assertTrue(self.observer.moving_xy)

    def test_noisy_step_to_a_new_plateau_is_not_a_slow_drag(self):
        rng = np.random.default_rng(85)
        for offset in (.008, .012, .016):
            for _ in range(10):
                self.observer.clear(poses=True)
                for i, noise in enumerate(rng.normal(0., .0015, 40)):
                    self.sample(i, noise + (offset if i >= 20 else 0.))
                    self.assertFalse(self.observer.moving_xy, (offset, i))

    def test_sweep_history_does_not_extend_a_stop_or_reverse_the_command(self):
        for axis, lag in ((0, .04), (1, .12)):
            with self.subTest(axis=axis):
                def path(t):
                    xy = np.zeros((len(t), 2))
                    xy[:, axis] = .15*np.clip(t-.4, 0., .55) - .15*np.clip(t-1.65, 0., .5)
                    return xy

                case = Scenario(half=.36, lag=lag, noise=1.5, transport=.04, axis=axis)
                t, _, _, v = run(case, path=path)
                stopped = (t >= .95) & (t < 1.65)
                self.assertGreaterEqual(np.min(v[stopped, axis]), -.001)
                self.assertLess(np.max(abs(v[(t >= 1.30) & stopped, axis])), .01)
                self.assertLess(np.min(v[(t >= 1.65) & (t < 2.05), axis]), -.01)
