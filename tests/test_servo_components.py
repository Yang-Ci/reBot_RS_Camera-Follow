"""Servo component wiring follows configuration and is isolated per run."""
import unittest
from pathlib import Path

import numpy as np

from robot_follow.configuration.follow import FollowConfiguration
from robot_follow.control.components import ServoComponents
from robot_follow.control.state import ServoState
from robot_follow.control.timing import LateralMotion, OpticalFlowSpeedLimit
from robot_follow.control.trajectory import JointTrajectory
from robot_follow.perception.palm_identity import Palm

ROOT = Path(__file__).resolve().parents[1]


class WristTrajectoryTests(unittest.TestCase):
    def setUp(self):
        self.ramp = JointTrajectory(acceleration_rise_s=.015)
        self.request = np.array([1., .5, 0., 0., 0., 0.])

    def step(self, target, limits=()):
        return self.ramp.update(target, .005, np.eye(6), limits, 1.4, .70)

    def test_acceleration_rises_together_and_reset_clears_history(self):
        speeds = np.array([self.step(self.request) for _ in range(4)])
        np.testing.assert_allclose(speeds[:, 1], speeds[:, 0] * .5)
        np.testing.assert_allclose(np.diff(speeds[:, 0], prepend=0.), [.04/3, .08/3, .04, .04])
        self.ramp.reset()
        np.testing.assert_allclose(self.step(self.request), speeds[0])

    def test_braking_and_wall_projection_take_precedence(self):
        self.ramp.previous[:] = [.5, 0., 0., 0., 0., 0.]
        self.assertAlmostEqual(self.step(np.zeros(6))[0], .46)
        wall = [(np.array([1., 0., 0.]), 0.)]
        self.assertAlmostEqual(self.step(self.request, wall)[0], 0.)
        self.assertLessEqual(self.step(self.request)[0], .04/3 + 1e-9)

    def test_table_projection_preserves_horizontal_ramp_until_reset(self):
        table = [(np.array([0., 0., -1.]), 0.)]
        request = np.array([1., 0., -.1, 0., 0., 0.])
        speeds = np.array([self.step(request, table) for _ in range(6)])
        np.testing.assert_array_equal(speeds[:, 2], 0.)
        np.testing.assert_allclose(np.diff(speeds[-3:, 0]), .04)
        self.assertGreater(self.ramp.projection_delta, 0.)
        self.ramp.reset()
        self.assertEqual(self.ramp.projection_delta, 0.)
        np.testing.assert_allclose(self.step(request), request * (.04 / 3))

    def test_blocked_axis_restarts_without_inheriting_tangential_acceleration(self):
        table = [(np.array([0., 0., -1.]), 0.)]
        request = np.array([1., 0., -.6, 0., 0., 0.])
        for _ in range(6):
            sliding = self.step(request, table)
        released = self.step(request)
        self.assertGreater(released[0] - sliding[0], .04 / 3)
        self.assertAlmostEqual(released[2], -.04 / 3)
        self.assertEqual(self.ramp.projection_delta, 0.)


class ServoComponentsTests(unittest.TestCase):
    def test_lateral_motion_requires_a_continuous_sweep_and_keeps_range(self):
        motion = LateralMotion()
        hand = Palm(0, np.array([.5, .375]), .15, 'Right', .35, visual_track=object())
        for seq, x in enumerate((0., .02, .04)):
            for _ in range(4):
                motion.update([x, 0., .35], hand, seq, seq*.04, .35)
            self.assertEqual(motion.weight > 0., seq == 2)
        position, velocity = np.array([.01, 0., .35]), np.array([.1, 0., -.3])
        self.assertEqual(motion.blend(position, velocity, True, None, .4), 1.)
        np.testing.assert_allclose(position, [.04, 0., .35])
        np.testing.assert_allclose(velocity, [.4, 0., -.3])
        motion.update([.02, 0., .35], hand, 3, .12, .35)
        self.assertTrue(motion.reversing)
        motion.blend(position, velocity, True, None, .4)
        np.testing.assert_allclose(velocity, [.06, 0., -.3])
        motion.update([0., 0., .35], hand, 4, .16, .35)
        motion.blend(position, velocity, True, None, .4)
        self.assertLess(velocity[0], 0.)
        hand.visual_track = object()
        motion.update([-.02, 0., .35], hand, 5, .20, .35)
        self.assertEqual(motion.weight, 0.)
        self.assertFalse(motion.reversing)

    def test_lateral_motion_ignores_rest_noise_spikes_and_expired_steps(self):
        motion = LateralMotion()
        hand = Palm(0, np.array([.5, .375]), .15, 'Right', .35, visual_track=object())
        for i, x in enumerate((0., .002, .003, -.040, .003, .003, .02, .04)):
            motion.update([x, .01, .35], hand, i, i*.02 + (.2 if i == 7 else 0.), .35)
            self.assertEqual(motion.weight, 0.)

    def test_image_correction_brakes_first_then_follows_confirmed_turn(self):
        motion = LateralMotion()
        hand = Palm(0, np.array([.5, .375]), .15, 'Right', .35, visual_track=object())

        def command(seq, x):
            motion.update([x, 0., .35], hand, seq, seq * .04, .35)
            v = np.array([.2, 0.])
            motion.correct_xy(v, .35, np.full(2, 2.), 1., .03, .22)
            self.assertEqual(v[1], 0.)
            return v[0]

        self.assertEqual(command(0, 0.), .2)
        self.assertEqual(command(1, .02), .2)
        self.assertEqual(command(1, .04), .2)
        self.assertGreater(command(2, .04), .2)
        self.assertTrue(motion.moving_along_sweep(np.array([.08, 0., 0.]), .06))
        self.assertFalse(motion.moving_along_sweep(np.array([0., .3, .3]), .06))
        braking = command(3, .02)
        self.assertGreaterEqual(braking, 0.)
        self.assertLess(braking, .2)
        self.assertEqual(command(3, .00), braking)
        self.assertTrue(-.22 <= command(4, 0.) < 0.)
        hand.visual_track = object()
        self.assertEqual(command(5, -.02), .2)

    def test_image_correction_expires_and_drops_outliers(self):
        hand = Palm(0, np.array([.5, .375]), .15, 'Right', .35, visual_track=object())
        for seq, x in ((3, .14), (6, .05)):
            motion = LateralMotion()
            for i in range(3):
                motion.update([.02 * i, 0., .35], hand, i, i * .04, .35)
            motion.update([x, 0., .35], hand, seq, seq * .04, .35)
            v = np.array([.1, 0.])
            motion.correct_xy(v, .35, np.ones(2), 1., .03, .6)
            np.testing.assert_array_equal(v, [.1, 0.])
            self.assertEqual(motion.weight, 0.)

    def test_closed_loop_turn_and_stationary_hand_after_camera_disturbance(self):
        from tools.compare_ibvs import Scenario, metrics, run

        sweep = Scenario(half=.32, amplitude=.08)
        trace = run(sweep)
        turn = metrics(sweep, trace)
        self.assertLessEqual(turn['turn_ms'], 190)
        self.assertLess(turn['mean_mm'], 53.)
        self.assertLessEqual(turn['peak_m_s'], .4)
        self.assertGreater(np.ptp(trace[2][:, 0]), .06)
        for noise in (0., 1.5):
            still = Scenario(amplitude=0., noise=noise)
            result = metrics(still, run(still))
            self.assertLess(result['end_mm'], 8.)
            self.assertLess(result['rest_swing_mm'], 1.)

    def test_optical_flow_limit_uses_elapsed_frames_and_recovers_on_measurements(self):
        limit = OpticalFlowSpeedLimit()
        self.assertEqual(limit.update(True, 1.), 1.)
        self.assertEqual(limit.update(False, 1.03), 1.)
        self.assertEqual(limit.update(True, 1.06), 1.)
        half = limit.update(True, 1.12)
        self.assertAlmostEqual(half, .675)
        self.assertEqual(limit.update(True, 1.12), half)
        self.assertAlmostEqual(limit.update(True, 1.19), .35)
        self.assertAlmostEqual(limit.update(False, 2.), .35)
        self.assertAlmostEqual(limit.update(False, 2.03), .35 + .65 / 6)
        for i in range(2, 8):
            limit.update(False, 2. + i * .03)
        self.assertEqual(limit.scale, 1.)

    def test_slow_palm_confirmation_uses_distinct_frames_and_has_a_deadline(self):
        state = ServoState()
        self.assertFalse(state.confirm_slow_palm(True, 1, 1., True))
        self.assertFalse(state.confirm_slow_palm(True, 1, 1.01, True))
        self.assertFalse(state.confirm_slow_palm(False, 2, 1.03, True))
        self.assertIsNone(state.slow_palm_seq)
        self.assertFalse(state.confirm_slow_palm(True, 3, 2., True))
        self.assertTrue(state.confirm_slow_palm(True, 4, 2.03, True))
        self.assertFalse(state.confirm_slow_palm(True, 5, 3., True))
        self.assertTrue(state.confirm_slow_palm(True, 5, 3.041, True))
        self.assertFalse(state.confirm_slow_palm(True, 6, 4., True))
        self.assertTrue(state.confirm_slow_palm(False, 6, 4.01, False))

    def test_bearing_depth_ekf_tracks_a_ray_and_recovers_after_loss(self):
        cfg = FollowConfiguration()
        parts = ServoComponents.from_configuration(cfg, bearing_depth=True)
        kf = parts.target_filter
        for i in range(80):
            z = .4 + i * .0005
            kf.update([.2*z, -.1*z, z], .02)
            self.assertGreater(np.min(np.linalg.eigvalsh(kf.P)), 0.)
        np.testing.assert_allclose(kf.position()[:2] / kf.position()[2], [.2, -.1], atol=1e-5)
        np.testing.assert_allclose(kf.velocity(), [.005, -.0025, .025], atol=.001)
        previous = kf.x.copy()
        kf.update([1., 1., 0.], .02)
        np.testing.assert_array_equal(previous, kf.x)
        kf.x[2] = -.001
        kf.update([.1, 0., .5], .02)
        np.testing.assert_array_equal(kf.x, [.1, 0., .5, 0., 0., 0.])

    def test_ekf_lateral_rest_jitter_and_motion_onset(self):
        for depth in (.35, .65):
            for seed in (304, *range(30)):
                with self.subTest(depth=depth, seed=seed):
                    cfg = FollowConfiguration()
                    cfg.apply_follow_cfg(cfg.load_follow_cfg(ROOT / 'config/follow.yaml'))
                    ekf = ServoComponents.from_configuration(cfg, bearing_depth=True).target_filter
                    rng = np.random.default_rng(seed)
                    t = np.arange(0., 2., .02)
                    xy, vx = [], []
                    for stamp in t:
                        point = np.array([.12 * depth + max(0., stamp - 1.6) * .1, .04, depth])
                        sigma = .0025 * depth / .35
                        ekf.update(point + rng.normal(size=3) * [sigma, sigma, .004], .02)
                        xy.append(ekf.position()[:2])
                        vx.append(ekf.velocity()[0])
                    rest = np.asarray(xy)[(t > .4) & (t < 1.6)]
                    self.assertLessEqual(rest.std(axis=0).max(), .0015)
                    onset = t[(t >= 1.6) & (np.asarray(vx) > .05)][0] - 1.6
                    self.assertLessEqual(onset, .23)

    def test_components_capture_config_and_keep_independent_state(self):
        config = FollowConfiguration()
        config.apply_follow_cfg(config.load_follow_cfg(ROOT / 'config/follow.yaml'))
        first = ServoComponents.from_configuration(config)
        second = ServoComponents.from_configuration(config)
        self.assertEqual(first.target_filter.q, config.kf_q)
        np.testing.assert_allclose(first.target_filter.r_vector,
                                   [config.kf_r_xy, config.kf_r_xy, config.kf_r_z])
        np.testing.assert_allclose(first.axis_noise.refs,
                                   [config.kf_axis_adapt_ref_xy, config.kf_axis_adapt_ref_xy,
                                    config.kf_axis_adapt_ref_z])
        self.assertEqual(first.state.ff_taper_now, config.ff_taper_dist)
        first.state.actual_velocity[0] = 1.
        first.target_filter.x[0] = 2.
        first.axis_noise.scales[0] = 1.5
        self.assertEqual(second.state.actual_velocity[0], 0.)
        self.assertEqual(second.target_filter.x[0], 0.)
        self.assertEqual(second.axis_noise.scales[0], 1.)


if __name__ == '__main__':
    unittest.main()
