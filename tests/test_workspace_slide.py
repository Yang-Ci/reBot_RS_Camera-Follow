"""Directional workspace limits, independent of camera hardware and motor I/O."""
from pathlib import Path
import unittest

import numpy as np
import yaml

from robot_follow.configuration.follow import FollowConfiguration
from robot_follow.configuration.validation import validate_follow_cfg
from robot_follow.control.boundary_home import (workspace_limits, project_velocity,
                                                 constrain_joint_velocity)
from robot_follow.control.servo import ServoSettings


class WorkspaceSlideTests(unittest.TestCase):
    profile = 'follow_gemini305.yaml'

    def setUp(self):
        root = Path(__file__).resolve().parents[1] / 'config'
        config = FollowConfiguration()
        values = config.load_follow_cfg(root / 'follow.yaml')
        values['workspace'].update(yaml.safe_load((root / self.profile).read_text())['workspace'])
        validate_follow_cfg(values)
        config.apply_follow_cfg(values)
        self.settings = ServoSettings.from_configuration(config)

    def slide(self, command, velocity, actual=None):
        actual = command if actual is None else actual
        v = np.array(velocity, dtype=float)
        limits = workspace_limits(command, actual, v, self.settings)
        return project_velocity(v, limits)

    def test_old_negative_y_line_no_longer_brakes_or_holds(self):
        self.assertEqual(self.settings.workspace_radius, .42)
        for y in (-.099, -.12, -.17, -.25):
            v = [.05, -.2, .02]
            np.testing.assert_allclose(self.slide([.16, y, .31], v), v)

    def test_closer_feedback_only_brakes_outward_axis_once(self):
        p, actual = [.2, 0., .4], [.385, 0., .4]
        v = [.2, .08, -.05]
        clipped = self.slide(p, v, actual)
        self.assertGreater(clipped[0], 0.)
        self.assertLess(clipped[0], .1)
        np.testing.assert_allclose(clipped[1:], v[1:])
        np.testing.assert_allclose(self.slide(actual, v), clipped)
        inward = [-.2, .08, -.05]
        np.testing.assert_allclose(self.slide(p, inward, actual), inward)

    def test_radial_and_corner_constraints_preserve_vertical_and_inward(self):
        p = np.array([.6, -.8, 0.]) * .42 + [0., 0., .34]
        tangent = np.array([.08, .06, .02])
        np.testing.assert_allclose(self.slide(p, tangent + [.06, -.08, 0.]), tangent, atol=1e-9)
        np.testing.assert_allclose(self.slide(p, tangent - [.06, -.08, 0.]), tangent - [.06, -.08, 0.])
        result = self.slide([.40, -.15, .33], [.2, -.2, .06])
        self.assertLessEqual(result[0], 1e-9)
        self.assertLessEqual(result[:2] @ [.40, -.15], 1e-9)
        self.assertAlmostEqual(result[2], .06)

    def test_no_extra_y_braking_on_southern_arc(self):
        p = [.12, -.40, .31]
        tangent = [-.10, -.03, 0.]
        np.testing.assert_allclose(self.slide(p, tangent), tangent)

    def test_joint_clipping_cannot_leak_through_wall(self):
        jac = np.eye(6)
        jac[0, 1] = .5
        limits = workspace_limits([.4, 0., .32], [.39, 0., .32], np.array([0., .2, .1]), self.settings)
        qdot = constrain_joint_velocity(np.array([.15, .2, .1, 0., 0., 0.]), jac, limits, .20)
        self.assertLessEqual((jac @ qdot)[0], 1e-9)
        self.assertGreater((jac @ qdot)[1], 0.)
        self.assertLessEqual(max(abs(qdot)), .2)


class D435iWorkspaceSlideTests(WorkspaceSlideTests):
    profile = 'follow_d435i.yaml'

    def test_right_arc_slows_outward_travel_but_allows_return(self):
        np.testing.assert_allclose(self.settings.workspace_min, [-.40, -.42, .03])
        np.testing.assert_allclose(self.settings.workspace_max, [.40, .40, .60])
        p = [0., -.40, .32]
        clipped = self.slide(p, [.05, -.20, .02])
        self.assertGreater(clipped[1], -.20)
        self.assertLess(clipped[1], 0.)
        np.testing.assert_allclose(clipped[[0, 2]], [.05, .02])
        inward = [.05, .20, .02]
        np.testing.assert_allclose(self.slide(p, inward), inward)
