"""Exercise the real 200 Hz sender for one tick, with no CAN device."""
import importlib
import math
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from robot_follow.runtime.diagnostics import ActualFeedbackSampler


class FollowSenderTests(unittest.TestCase):
    def setUp(self):
        with patch.dict(sys.modules, {'motorbridge': SimpleNamespace(Controller=Mock, Mode=Mock)}):
            self.module = importlib.import_module('vendor.rebot_control.rebot.controller')
        self.arm = self.module.ReBotRSMITController()
        self.arm.motors = [Mock() for _ in range(7)]
        self.arm.motors[-1].send_mit.side_effect = lambda *args: self.arm.worker_stop_event.set()

    def tick(self):
        self.arm.worker_stop_event.clear()
        self.arm._control_loop()
        return np.array([motor.send_mit.call_args.args[:2] for motor in self.arm.motors])

    def test_assistance_uses_limited_step_and_only_matching_arm_axes(self):
        self.arm.set_max_speeds([10.] * 7)
        self.arm.set_follow_targets([30.] * 7, [1., -1., 0.1, 0., 0., 0.], 0.25)
        tick = self.tick()
        np.testing.assert_allclose(tick[:, 1], [0.25 * math.radians(10), 0., .025, 0., 0., 0., 0.])
        self.assertLessEqual(tick[2, 0], 0.1 / self.arm.control_hz)

    def test_adapter_suppresses_assistance_at_limit_and_during_observation_loss(self):
        with patch.dict(sys.modules, {'pinocchio': Mock()}):
            adapter_class = importlib.import_module('rebot_adapter').RebotAdapter
        adapter = object.__new__(adapter_class)
        adapter.io = SimpleNamespace(arm=self.arm, gripper_deg=0.,
                                     send_joint_positions_deg=self.arm.set_joint_angles)
        adapter.q_min, adapter.q_max = -np.ones(6), np.ones(6)
        adapter._q_target = np.array([1., 0., 0., 0., 0., 0.])
        adapter._last_cmd_time = 0.
        adapter.mit_velocity_gain = .15
        adapter.joint_vel_cmd(np.ones(6))
        packet = self.tick()
        self.assertEqual(packet[0, 1], 0.)
        self.assertGreater(packet[1, 1], 0.)
        adapter.joint_vel_cmd(np.ones(6), assist=False)
        np.testing.assert_array_equal(self.tick()[:, 1], np.zeros(7))
        adapter.joint_vel_cmd(np.ones(6))
        adapter.hold()
        np.testing.assert_array_equal(self.tick()[:, 1], np.zeros(7))

    def test_position_command_shutdown_and_timeout_remove_assistance(self):
        for case in ('hold', 'single', 'shutdown', 'stale'):
            with self.subTest(case=case), patch.object(self.module.time, 'monotonic') as clock:
                clock.return_value = 10.0
                self.arm.shutdown_started = False
                self.arm.set_follow_targets([30.] * 7, [0.1] * 6, 0.25)
                if case == 'hold':
                    self.arm.set_joint_angles([20.] * 7)
                elif case == 'single':
                    self.arm.set_joint_angle(1, 20.)
                elif case == 'shutdown':
                    self.arm.shutdown_started = True
                else:
                    clock.return_value += .041
                np.testing.assert_array_equal(self.tick()[:, 1], np.zeros(7))


class CachedSamplerTests(unittest.TestCase):
    def test_device_age_is_preserved_and_failure_clears_all_axes(self):
        robot = Mock()
        reader = robot.get_cached_feedback
        reader.return_value = (np.ones(6), np.zeros(6), 10.)
        sampler = ActualFeedbackSampler(robot, hz=100, cached=True)
        with patch('robot_follow.runtime.diagnostics.time.monotonic') as clock:
            clock.return_value = 10.015
            self.assertTrue(sampler.sample_once())
            self.assertEqual(sampler.snapshot()['time'], 10.)
            clock.return_value = 10.041
            self.assertIsNone(sampler.snapshot())
            reader.side_effect = RuntimeError('old reply')
            self.assertFalse(sampler.sample_once())
            self.assertIsNone(sampler.snapshot())
        robot.get_current_pos.assert_not_called()
        robot.get_paced_feedback.assert_not_called()
