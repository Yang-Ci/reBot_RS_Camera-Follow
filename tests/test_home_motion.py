"""Exercise HOME trajectories and return handoffs with fake motors."""
import importlib
import math
import sys
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from robot_follow.configuration.joint_coordinates import require_matching_home
from robot_follow.control.gravity_sender import GravitySender
from robot_follow.runtime.resources import RuntimeResources


class HomeMotionTests(unittest.TestCase):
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

    def test_different_starts_use_the_same_absolute_home_then_park_at_zero(self):
        with patch.dict(sys.modules, {'pinocchio': Mock()}):
            module = importlib.import_module('rebot_adapter')
        robot = object.__new__(module.RebotAdapter)
        robot.io = SimpleNamespace(arm=self.arm, gripper_deg=48.)
        robot.q_min, robot.q_max = np.full(6, -3.), np.full(6, 3.)
        goal = np.deg2rad([13.5, 23.86, 19.8, 11.52, .8, .92])
        saved = {'home_joint_pos': goal.tolist()}
        fixed = {'joint_offset_rad': [.01, .02, -.03, .04, -.05, .06]}
        self.arm.control_hz = 20.
        for start in ([-22., 20., 30., -2., 6., -30.], [35., 40., 56., 30., 0., 18.]):
            with self.subTest(start=start):
                self.arm.command_positions[:] = np.deg2rad([*start, 48.])
                robot.move_to_joints(require_matching_home(saved, fixed), wait=False,
                                     synchronized_home=True, require_exact_target=True)
                with patch.object(self.module, 'time', SimpleNamespace(perf_counter=lambda: 0., sleep=lambda _: None)):
                    for _ in range(200):
                        sent = self.tick()[:, 0]
                        if self.arm._home_waypoints is None:
                            break
                np.testing.assert_allclose(sent[:6], goal, rtol=0., atol=1e-14)
                self.assertAlmostEqual(math.degrees(sent[6]), 48.)
                plan = self.module.ReturnPlan.build(sent, self.arm.config.return_zero,
                                                    self.arm.control_hz, motor_ids=range(1, 8), thermal=False)
                np.testing.assert_array_equal(list(plan.samples())[-1][0], np.zeros(7))

    def test_home_approach_completes_one_quintic_for_all_axes_within_speed_limit(self):
        with patch.dict(sys.modules, {'pinocchio': Mock()}):
            module = importlib.import_module('rebot_adapter')
        robot = object.__new__(module.RebotAdapter)
        robot.io = SimpleNamespace(arm=self.arm, gripper_deg=6.)
        robot.q_min, robot.q_max = np.full(6, -3.), np.full(6, 3.)
        robot.get_current_pos = Mock(side_effect=AssertionError('normal HOME should finish on its command'))
        start = np.array([-.09, -.12, -.21, -.24, 1.43, .44])
        goal = np.array([-37.15, 35.31, 48.21, -24.78, 8.30, -.59])
        self.arm.command_positions[:] = np.deg2rad([*start, 6.])
        self.arm.control_hz = 20.
        packets = []
        def now():
            return len(packets) / self.arm.control_hz
        def advance(seconds):
            for _ in range(round(seconds * self.arm.control_hz)):
                packets.append(np.rad2deg(self.tick()[:, 0]))
        with patch.object(module, 'time', SimpleNamespace(time=now, sleep=advance, monotonic=now)), \
                patch.object(self.module, 'time', SimpleNamespace(perf_counter=now, sleep=lambda _: None)):
            robot.move_to_joints(np.deg2rad(goal), speed_deg_s=4., synchronized_home=True,
                                 actual_tolerance_deg=None,
                                 raise_on_timeout=True, timeout=15.)
        steps = math.ceil(2.0 * max(abs(goal - start)) / 4. * self.arm.control_hz)
        self.assertGreaterEqual(len(packets), steps)
        samples = np.array(packets)
        s = np.minimum(np.arange(1, len(samples) + 1) / steps, 1.)
        expected = start + np.outer(10*s**3 - 15*s**4 + 6*s**5, goal-start)
        np.testing.assert_allclose(samples[:, :6], expected, atol=1e-9)
        speed = np.diff(np.vstack([start, samples[:, :6]]), axis=0) * self.arm.control_hz
        self.assertLessEqual(np.max(abs(speed)), 4.)
        np.testing.assert_allclose(samples[:, 6], 6.)

    def test_home_waits_for_cached_actual_arrival_without_synchronous_reads(self):
        with patch.dict(sys.modules, {'pinocchio': Mock()}):
            module = importlib.import_module('rebot_adapter')
        robot = object.__new__(module.RebotAdapter)
        robot.io = SimpleNamespace(arm=self.arm, gripper_deg=0.)
        robot.q_min, robot.q_max = np.full(6, -3.), np.full(6, 3.)
        robot.get_current_pos = Mock(side_effect=AssertionError('unexpected synchronous read'))
        goal = robot.get_command_pos()
        read_actual = Mock(side_effect=[goal + .10, goal.copy()])
        robot.move_to_joints(goal, synchronized_home=True, read_actual_joints=read_actual,
                             raise_on_timeout=True)
        self.assertEqual(read_actual.call_count, 2)
        robot.get_current_pos.assert_not_called()

    def test_hold_replaces_home_trajectory_mid_move(self):
        self.arm.set_home_target([30.] * 6 + [0.])
        self.tick()
        held = self.arm.get_command_angles()
        self.arm.set_joint_angles(held)
        np.testing.assert_allclose(np.rad2deg(self.tick()[:, 0]), held, atol=1e-12)

    def test_exit_request_cancels_home_before_arrival(self):
        with patch.dict(sys.modules, {'pinocchio': Mock()}):
            module = importlib.import_module('rebot_adapter')
        robot = object.__new__(module.RebotAdapter)
        robot.io = SimpleNamespace(arm=self.arm, gripper_deg=0.,
                                   send_joint_positions_deg=self.arm.set_joint_angles)
        robot.q_min, robot.q_max = np.full(6, -3.), np.full(6, 3.)
        def exiting():
            self.tick()
            return self.arm.get_command_angles()[2] > 0.
        with self.assertRaises(InterruptedError):
            robot.move_to_joints(np.full(6, .5), synchronized_home=True,
                                 cancel_requested=exiting)
        held = self.arm.get_command_angles()
        np.testing.assert_allclose(np.rad2deg(self.tick()[:, 0]), held, atol=1e-12)

    def test_zero_return_uses_independent_arm_and_gripper_clocks_except_on_overheat(self):
        start_deg = [-50.3, 29., 22., .9, -25.9, -1.1, 240.7]
        for gripper, thermal, measured in ((280.67, False, True), (278.65, False, True),
                                          (5., False, True), (240.7, True, True),
                                          (280.67, False, False)):
            with self.subTest(gripper=gripper, thermal=thermal, measured=measured):
                start_deg[-1] = gripper
                start = np.deg2rad(start_deg)
                self.arm.control_hz = 20.
                plan = self.module.ReturnPlan.build(start, self.arm.config.return_zero, self.arm.control_hz,
                                        motor_ids=range(1, 8), thermal=thermal, measured=measured)
                packets = [np.array(q) for q, _ in plan.samples()]
                slope = 1.875
                arm_time = max(3., slope * 50.3 / 30.)
                grip_speed = 90. if measured and not thermal else 30.
                grip_time = max(3., slope * gripper / grip_speed)
                if thermal:
                    arm_time = grip_time = max(arm_time, grip_time)
                ticks = np.ceil(np.array([arm_time] * 6 + [grip_time]) * self.arm.control_hz)
                u = np.minimum(np.arange(1, max(ticks) + 1)[:, None] / ticks, 1.)
                progress = u**3 * (10 - 15*u + 6*u**2)
                np.testing.assert_allclose(packets, start * (1 - progress), atol=1e-12)
                np.testing.assert_array_equal(packets[-1], np.zeros(7))
                peak = np.max(np.abs(np.diff(np.rad2deg([start, *packets]), axis=0)), axis=0) * self.arm.control_hz
                self.assertLessEqual(peak[:6].max(), 30.)
                self.assertLessEqual(peak[6], grip_speed)
                self.assertEqual(len(packets), max(ticks))

    def test_invalid_gripper_return_speed_fails_before_motor_start(self):
        for speed in (True, 0, -1, float('nan'), float('inf'), 91, '90'):
            with self.subTest(speed=speed), self.assertRaises(ValueError):
                replace(self.arm.config.return_zero, gripper_max_speed_deg_s=speed)

    def test_follow_exit_keeps_preload_then_transfers_to_gravity(self):
        self.check_supported_exit(stale=False)

    def test_follow_exit_fades_support_after_a_stale_joint_reply(self):
        self.check_supported_exit(stale=True)

    def check_supported_exit(self, *, stale):
        with patch.dict(sys.modules, {'pinocchio': Mock()}):
            adapter = importlib.import_module('rebot_adapter')
        robot = object.__new__(adapter.RebotAdapter)
        robot.io = SimpleNamespace(arm=self.arm, gripper_deg=0.,
                                   send_joint_positions_deg=self.arm.set_joint_angles)
        robot.joint_names = list(range(6))
        robot.model = SimpleNamespace(effortLimit=[36.] * 3 + [14.] * 3,
                                      getJointId=int, joints=[SimpleNamespace(idx_v=i) for i in range(6)])
        robot.gravity_torque = Mock(return_value=np.array([0., -9., 7., 2., 0., 0.]))
        held = np.deg2rad([0., 101.01, 69.43, 8.31, 0., 0., 0.])
        actual = np.deg2rad([0., 104.25, 66.79, 6.28, 0., 0., 0.])
        self.arm.command_positions[:] = held
        self.arm.controller = bridge = Mock()
        motors = self.arm.motors.copy()
        # All participants use one clock. Host scheduling must not turn the
        # nominal case into the >40 ms cache-expiry case.
        elapsed = 0.
        def advance(seconds):
            nonlocal elapsed
            elapsed += seconds
            if elapsed > 5.:
                raise RuntimeError('simulated stop did not finish')
        clock = SimpleNamespace(monotonic=lambda: elapsed, perf_counter=lambda: elapsed,
                                time=lambda: elapsed, sleep=advance)
        def snapshot(motor, index, angle):
            seq = motor.send_mit.call_count
            position = motor.send_mit.call_args.args[0] if seq else angle
            age = .045 if stale and index == 2 and .85 <= elapsed < .86 else 0.
            return SimpleNamespace(
                state=SimpleNamespace(pos=position, vel=0., status_code=2, can_id=index,
                                      arbitration_id=0, t_mos=35., fault_code=0),
                feedback_age_s=age, feedback_sequence=seq)
        for i, (motor, angle) in enumerate(zip(motors, actual), 1):
            motor.robstride_get_param_f32.return_value = angle
            motor.get_state.return_value = SimpleNamespace(fault_code=0, t_mos=35.)
            motor.get_state_snapshot.side_effect = lambda m=motor, j=i, q=angle: snapshot(m, j, q)
        # Compress the fake trajectory while exercising the full stop worker.
        self.arm.config = replace(self.arm.config, return_zero=replace(
            self.arm.config.return_zero, min_time_s=.65, max_speed_deg_s=400., settle_time_s=.03))
        with patch.object(self.module, 'time', clock), patch.object(adapter, 'time', clock), \
                patch('robot_follow.runtime.resources.time', clock), \
                patch('robot_follow.control.gravity_sender.GravitySender',
                      lambda arm: GravitySender(arm, clock=clock.monotonic)), \
                RuntimeResources() as resources:
            resources.robot = robot
        for motor, angle in zip(motors[:6], held):
            first = motor.send_mit.call_args_list[0].args
            self.assertEqual(first[0], angle)
            self.assertEqual(first[1], 0.)
            self.assertEqual(first[4], 0.)
        support = [0., -8.82, 6.86, 2., 0., 0., 0.]
        if stale:
            torques = np.array([abs(c.args[4]) for c in motors[1].send_mit.call_args_list])
            self.assertAlmostEqual(torques.max(), 8.82)
            fade = torques[torques.argmax():]
            self.assertTrue(np.all(np.diff(fade) <= 1e-12))
            self.assertLessEqual(np.max(-np.diff(fade)), 8.82 / (.5 * self.arm.control_hz) + 1e-10)
        np.testing.assert_allclose([m.send_mit.call_args.args[4] for m in motors],
                                   np.zeros(7) if stale else support)
        self.assertTrue(all(abs(m.send_mit.call_args.args[0]) < 1e-12 for m in motors))
        self.assertTrue(self.arm.normal_return_complete)
        bridge.disable_all.assert_called_once()
