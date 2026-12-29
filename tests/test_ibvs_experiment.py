"""The image controller is an offline benchmark, never a hardware setting."""
import unittest
from types import SimpleNamespace

import numpy as np

from tools.compare_ibvs import CENTRE, FOCAL, NOMINAL, Scenario, feedforward, image_target, run


class ImageServoExperimentTests(unittest.TestCase):
    def test_range_is_only_a_gate(self):
        pixel = CENTRE + FOCAL * [.1, -.2]
        for z in (.21, .35, .60):
            np.testing.assert_allclose(image_target(pixel, z), NOMINAL*np.array([.1, -.2, 1.]))
        for z in (None, np.nan, 0., .19, 2.):
            self.assertIsNone(image_target(pixel, z))
        self.assertIsNone(image_target(pixel, .35, hands=2))
        self.assertIsNone(image_target([np.nan, 0], .35))

    def test_measurement_time_motion_cancels_apparent_velocity(self):
        cfg = SimpleNamespace(target_stale_s=.12, ff_kf_deadband_off=.06, ff_max_vel=.6)
        delta = np.array([.25, -.125])
        samples = [(t, -t*delta, t*delta) for t in (0., .04, .09)]
        np.testing.assert_allclose(feedforward(samples, False, cfg), -delta)
        np.testing.assert_allclose(feedforward(samples, True, cfg), [0., 0.])
        np.testing.assert_allclose(feedforward(samples[::-1], False, cfg), [0., 0.])

    def test_single_hand_approach_does_not_command_forward_motion(self):
        for mode in ('ibvs', 'ibvs_compensated'):
            _, _, position, velocity = run(Scenario(depth=.25, half=.32, amplitude=.06), mode)
            self.assertLessEqual(np.max(abs(velocity)), .4)
            self.assertGreater(np.max(abs(position[:, 0])), .01)
            np.testing.assert_allclose(position[:, 2], 0.)
            np.testing.assert_allclose(velocity[:, 2], 0.)

    def test_static_hand_with_camera_disturbance(self):
        case = Scenario(amplitude=0., noise=0.)
        plain = run(case, 'ibvs')
        corrected = run(case, 'ibvs_compensated')
        np.testing.assert_allclose(plain[3], corrected[3], atol=1e-10)
        self.assertLess(abs(corrected[2][-1, 0]), .006)
