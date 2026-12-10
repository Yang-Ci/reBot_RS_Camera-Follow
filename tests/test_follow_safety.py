"""Hardware-free checks for the tabletop guard and deliberate startup."""
import math
import queue
import threading
import time
import types
import unittest
from unittest import mock

import numpy as np

from robot_follow.configuration.follow import FollowConfiguration
from robot_follow.control.components import ServoComponents
from robot_follow.control.depth_recovery import DepthTargetRecovery
from robot_follow.control.guards import apply_stationary_joint_hold, pause_runtime_workspace
from robot_follow.control.servo import ServoContext, ServoSettings, run_servo_loop
from robot_follow.control.table_safety import feedback_error, limit_downward_velocity
from robot_follow.perception.start_gesture import OpenPalmStartGate, is_open_palm
from robot_follow.runtime.control import RunControl
from robot_follow.runtime.observation import TargetObservation
from robot_follow.runtime.telemetry import PhaseTelemetry


class GestureTests(unittest.TestCase):
    @staticmethod
    def open_hand():
        points = [types.SimpleNamespace(x=.5, y=.7) for _ in range(21)]
        for x, mcp in zip((.32, .43, .54, .65), (5, 9, 13, 17)):
            for index, y in ((mcp, .7), (mcp+1, .55), (mcp+2, .43), (mcp+3, .30)):
                points[index] = types.SimpleNamespace(x=x, y=y)
        points[4] = types.SimpleNamespace(x=.1, y=.5)
        return points

    def test_open_hand_requires_real_extended_fingers(self):
        points = self.open_hand()
        self.assertTrue(is_open_palm(points, 640, 480))
        points[8] = types.SimpleNamespace(x=.32, y=.69)
        self.assertFalse(is_open_palm(points, 640, 480))
        self.assertFalse(is_open_palm(None, 640, 480))

    def test_two_seconds_of_continuous_fresh_valid_frames(self):
        gate = OpenPalmStartGate()
        for i in range(20):
            self.assertFalse(gate.update(i*.1, eligible=True, opened=True))
        self.assertTrue(gate.update(2., eligible=True, opened=True))
        self.assertFalse(gate.update(3.1, eligible=True, opened=True))
        gate.reset()
        for i in range(20):
            self.assertFalse(gate.update(i*.1, eligible=True, opened=True))
        self.assertFalse(gate.update(2., eligible=False, opened=True))
        self.assertFalse(gate.update(5., eligible=True, opened=True))
        self.assertFalse(gate.update(5.3, eligible=True, opened=True))

    def test_one_second_restarts_only_after_each_successful_home(self):
        gate = OpenPalmStartGate()
        def frame(t, arrival=None, opened=True):
            return gate.update(t, eligible=True, opened=opened, home_arrival=arrival)
        for i in range(20):
            self.assertFalse(frame(i/10))
        self.assertTrue(frame(2.))
        for arrival in (8., 17.):
            self.assertFalse(frame(arrival-.02, arrival))
            for i in range(9):
                self.assertFalse(frame(arrival+i/10, arrival))
            self.assertFalse(frame(arrival+.9, arrival, False))
            for i in range(10):
                self.assertFalse(frame(arrival+1+i/10, arrival))
            self.assertTrue(frame(arrival+2., arrival))
            self.assertFalse(frame(arrival+2.1, arrival))


class TableGuardTests(unittest.TestCase):
    def test_feedback_requires_fresh_finite_and_matching_angles(self):
        sample = {'time': 10., 'read_ms': 30., 'actual': np.zeros(6), 'command': np.zeros(6)}
        self.assertEqual(feedback_error(sample, 10.2), '')
        self.assertIn('过期', feedback_error(sample, 10.3))
        self.assertIn('缺失', feedback_error(None, 10.2))
        self.assertEqual(feedback_error({**sample, 'actual': np.deg2rad([39., 0, 0, 0, 0, 0])}, 10.2), '')
        self.assertIn('偏差', feedback_error({**sample, 'actual': np.deg2rad([41., 0, 0, 0, 0, 0])}, 10.2))
        self.assertIn('偏差', feedback_error({**sample, 'actual': np.ones(6)}, 10.2))
        self.assertIn('无效', feedback_error({**sample, 'actual': [float('nan')]*6}, 10.2))
        self.assertIn('过期', feedback_error({**sample, 'time': 11.}, 10.2))

    def test_guard_slows_downward_and_stops_below_limit(self):
        speed, stop = limit_downward_velocity(-.1, .265, .265)
        self.assertFalse(stop)
        self.assertAlmostEqual(speed, -.05)
        self.assertEqual(limit_downward_velocity(.1, .265, .265), (.1, False))
        self.assertLessEqual(abs(limit_downward_velocity(-.7, .3, .3)[0]), .07 / .6 + 1e-9)
        self.assertEqual(limit_downward_velocity(-.1, .3, .23), (0., True))
        with self.assertRaises(ValueError):
            limit_downward_velocity(-.1, float('nan'), .3)
        with self.assertRaises(ValueError):
            limit_downward_velocity(-.1, .3, float('nan'))


class DepthRecoveryTests(unittest.TestCase):
    def test_305_compares_frozen_palm_with_measurement_and_blends_from_command(self):
        gate = DepthTargetRecovery(np.array([0., 0., .35]), allow_new_position=True)
        measurement = np.array([.023661, .132903, .311220])
        command = np.array([.060324, .195129, .325140])
        weak = np.array([.023470, .142571, .35])
        gate.apply(command, 1., True, measurement=measurement)
        self.assertEqual(gate.update(weak, True, True, 283, 1., bridged=True), 1.)
        self.assertFalse(gate.holding)
        # A real lateral jump still holds at the last command, not the raw palm.
        gate.update(weak + [.10, 0., 0.], True, True, 284, 1.03)
        self.assertTrue(gate.holding)
        np.testing.assert_array_equal(gate.anchor, command)
        for i in range(3):
            w = gate.update(measurement, True, False, 285+i, 1.06+i*.03)
        self.assertFalse(gate.holding)
        np.testing.assert_array_equal(gate.apply(measurement, w, True, measurement=measurement), command)
        np.testing.assert_array_equal(gate.reference, measurement)

    def test_relocated_moving_palm_blends_in_after_five_distinct_measurements(self):
        neutral = np.array([0., 0., .35])
        gate = DepthTargetRecovery(neutral, allow_new_position=True)
        gate.apply(neutral, 1., True)
        start = neutral + [-.16, -.1, .02]
        gate.update(start, True, True, 1, .01)
        for i in range(5):
            point = start + [i*.016, i*.007, 0.]
            w = gate.update(point, True, False, 2+i, 1.+.04*i, measured_at=.5+.04*i)
            if i < 4:
                self.assertTrue(gate.holding)
                gate.update(point, True, False, 2+i, 1.01+.04*i, measured_at=.5+.04*i)
                self.assertTrue(gate.holding)
        self.assertFalse(gate.holding)
        self.assertEqual(w, 0.)
        np.testing.assert_array_equal(gate.apply(point, w, True, measurement=point), neutral)

    def test_moving_recovery_requires_continuous_trusted_depth(self):
        neutral = np.array([0., 0., .35])
        for fault in ('missing', 'frozen', 'bridged', 'skip', 'backwards', 'jump', 'reversal'):
            with self.subTest(fault=fault):
                gate = DepthTargetRecovery(neutral, allow_new_position=True)
                p = neutral + [.16,.10,0.]
                gate.apply(neutral, 1., True)
                gate.update(p, True, True, 0, .01)
                for i in range(5):
                    point = p + [i*.018, 0., 0.]
                    if i == 2 and fault in ('jump', 'reversal'):
                        point = point + ([0., 0., .08] if fault == 'jump' else [-.035, 0., 0.])
                    gate.update(point, not (fault == 'missing' and i == 2), fault == 'frozen' and i == 2,
                                i+1+(fault == 'skip' and i>=2), .1+.04*i,
                                bridged=fault == 'bridged' and i == 2,
                                measured_at=.1+.04*i-(.08 if fault == 'backwards' and i == 2 else 0.))
                self.assertTrue(gate.holding)

    def test_new_position_requires_stable_measured_frames_and_blends_from_neutral(self):
        neutral = np.array([0., 0., .35])
        gate = DepthTargetRecovery(neutral, allow_new_position=True)
        gate.apply(neutral + [.02, 0., 0.], 1., trusted=True)
        palm = np.array([-.18, .07, .43])
        gate.update(palm, True, True, 1, .03)
        for seq in range(2, 8):
            gate.update(palm + [0., 0., .50], True, False, seq, seq / 30)
        self.assertTrue(gate.holding)
        for seq in range(8, 12):
            gate.update(palm, True, False, seq, seq / 30)
        gate.update(palm, True, False, 12, .4, bridged=True)
        for seq in range(13, 17):
            gate.update(palm, True, False, seq, seq / 30)
        palm = palm + [.03, 0., 0.]
        for seq in range(17, 21):
            for _ in range(3):
                gate.update(palm, True, False, seq, seq / 30)
                self.assertTrue(gate.holding)
        w = gate.update(palm, True, False, 21, .70)
        self.assertFalse(gate.holding)
        np.testing.assert_allclose(gate.apply(palm, w, True), neutral)
        w = gate.update(palm, True, False, 24, .80)
        np.testing.assert_allclose(gate.apply(palm, w, True), (neutral + palm) / 2)
        w = gate.update(palm, True, False, 28, .93)
        np.testing.assert_allclose(gate.apply(palm, w, True), palm)

    def test_frozen_jump_followed_by_consistent_fresh_frames_and_blend(self):
        neutral = np.array([0., 0., .35])
        gate = DepthTargetRecovery(neutral)
        old = np.array([-.004, .006, .376])
        jump = np.array([-.156, .060, .35])
        new = np.array([-.193, .159, .407])
        near = old + [.025, .01, .015]
        gate.apply(old, 1., trusted=True)
        def tick(target, frozen, seq, now, visible=True):
            weight = gate.update(target, visible, frozen, seq, now)
            return gate.apply(target, weight, visible and not frozen and not gate.holding)
        np.testing.assert_allclose(tick(jump, True, 179, .01), old)
        tick(new, False, 184, .40)
        tick(new, False, 184, .41)
        tick(new, False, 185, .43)
        self.assertTrue(gate.holding)
        tick(new, False, 185, .44, visible=False)
        for seq in range(186, 197):
            np.testing.assert_allclose(tick(new, False, seq, .47 + (seq - 186) * .03), old)
            self.assertTrue(gate.holding)
        tick(near, False, 197, .80)
        tick(near, False, 198, .83)
        tick(old + [0., 0., .15], False, 199, .86)  # same xy, incompatible depth
        tick(near, False, 200, .89)
        tick(near, False, 200, .90)
        tick(near, False, 201, .92)
        self.assertTrue(gate.holding)
        np.testing.assert_allclose(tick(near, False, 202, .95), old)
        self.assertFalse(gate.holding)
        np.testing.assert_allclose(tick(near, False, 203, 1.05), (old + near) / 2)
        np.testing.assert_allclose(tick(near, False, 204, 1.16), near)

    def test_small_freeze_preserves_tracking_but_far_reacquisition_waits(self):
        gate = DepthTargetRecovery(np.array([0., 0., .35]))
        start = np.array([.02, .01, .4])
        near = start + [.01, -.005, -.05]
        far = start + [.15, 0., 0.]
        gate.apply(start, 1., trusted=True)
        self.assertEqual(gate.update(near, True, True, 2, .01), 1.)
        self.assertEqual(gate.update(far, True, False, 3, .04), 0.)
        self.assertTrue(gate.holding)
        gate.reset()
        self.assertEqual(gate.update(far, True, False, 4, .07), 1.)
        gate.reset()
        self.assertEqual(gate.update(near, True, True, 1, .01), 0.)
        for seq in (2, 3, 4):
            gate.update(far, True, False, seq, seq * .03)
        self.assertFalse(gate.holding)

    def test_recenter_at_desired_depth_resumes_without_chasing_old_target(self):
        neutral = np.array([0., 0., .35])
        gate = DepthTargetRecovery(neutral)
        old = np.array([.18, .10, .40])
        gate.apply(old, 1., trusted=True)
        gate.update(neutral, True, True, 1, .01)
        for seq in (2, 3, 4):
            gate.update(neutral + [0., 0., .14], True, False, seq, seq * .03)
        self.assertTrue(gate.holding)
        nearby = neutral + [-.046, .060, -.007]
        for seq in (5, 6, 7):
            gate.update(nearby, True, False, seq, seq * .03, bridged=True)
        self.assertTrue(gate.holding)
        for seq in (8, 9, 10):
            weight = gate.update(nearby, True, False, seq, seq * .03)
            if seq < 10:
                self.assertEqual(gate.update(nearby, False, False, seq, seq * .03 + .01,
                                             waiting_for_frame=True), 0.)
                self.assertTrue(gate.holding)
        self.assertFalse(gate.holding)
        np.testing.assert_allclose(gate.apply(nearby, weight, trusted=True), neutral)


class FakeRobot:
    def __init__(self):
        self.holds = 0
        self.commands = []
        self.q = np.zeros(6)
        self.q_min = np.full(6, -3.)
    def hold(self): self.holds += 1
    def get_command_pos(self): return self.q.copy()
    def is_stopping(self): return False
    def joint_vel_cmd(self, q): self.commands.append(np.array(q))


class FakeFeedback:
    def __init__(self, robot): self.robot, self.available = robot, True
    def snapshot(self):
        if not self.available: return None
        return {'time': time.monotonic(), 'read_ms': 1.,
                'actual': self.robot.q.copy(), 'command': self.robot.q.copy()}


class ServoSafetyIntegrationTests(unittest.TestCase):
    def setUp(self):
        cfg = FollowConfiguration()
        parts = ServoComponents.from_configuration(cfg)
        self.robot = FakeRobot()
        self.feedback = FakeFeedback(self.robot)
        self.height = .31
        self.stop = threading.Event()
        self.lock = threading.Lock()
        self.control = RunControl()
        self.observation = TargetObservation(position_cam=[.03, 0, .35], visible=True,
                                             sequence=1, observed_at=time.monotonic())
        self.commands = queue.SimpleQueue()
        self.status = {'joint_speed': 0., 'error': '', 'active': False}
        self.context = ServoContext(
            stop_ctrl=self.stop, web_control=True, web_commands=self.commands,
            lock=self.lock, control=self.control, follow_enabled=True, robot=self.robot,
            servo_state=parts.state, observation=self.observation, near_limit_home=False,
            feedback_sampler=self.feedback, home_joint_pos=np.zeros(6), control_status=self.status,
            axis_q_gate=parts.axis_noise, kf=parts.target_filter, fast_start=parts.fast_start,
            slow_follow=parts.slow_follow, desired_depth=.35, lead_gate=parts.lead,
            t_tcp_camera=np.eye(4), lambda_gain_xyz=np.ones(3), desired_rotation=np.eye(3),
            max_vel_cart=.1, static_vel_hold=parts.static_hold, stationary_joint_hold=True,
            stationary_joint_hold_active=[False], diag_recorder=None, live_publisher=None,
            feedback_hz=20, compute_tcp_fk_and_jacobian=lambda robot, q:(np.array([.1,0,self.height]), np.eye(3), np.eye(6)),
            pause_outside_workspace=pause_runtime_workspace, apply_stationary_joint_hold=apply_stationary_joint_hold,
            table_safety_enabled=True)
        self.thread = threading.Thread(target=run_servo_loop,
                                       args=(self.context, ServoSettings.from_configuration(cfg)))
        self.thread.start()

    def tearDown(self):
        self.stop.set()
        self.thread.join(2)
        self.assertFalse(self.thread.is_alive())

    def wait_for(self, predicate):
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            if predicate(): return
            time.sleep(.005)
        self.fail(f'timed out: following={self.control.following} status={self.status}')

    def refresh(self, visible=True, frozen=False):
        with self.lock:
            self.observation.visible = visible
            self.observation.frozen = frozen
            self.observation.observed_at = time.monotonic()
            self.observation.sequence += 1

    def test_305_weak_observations_command_only_lateral_motion(self):
        from dataclasses import replace
        self.stop.set()
        self.thread.join(1)
        self.assertFalse(self.thread.is_alive())
        self.stop.clear()
        self.context.stabilize_palm = True
        rows = []
        self.context.diag_recorder = types.SimpleNamespace(log=rows.append)
        settings = replace(ServoSettings.from_configuration(FollowConfiguration()), kf_enable=False)
        self.thread = threading.Thread(target=run_servo_loop, args=(self.context, settings))
        self.thread.start()
        self.refresh()
        self.commands.put(True)
        self.wait_for(lambda: self.status['active'])
        with self.lock:
            self.observation.position_cam = [.075, .01, .70]
            self.observation.bridged = True
        for _ in range(8):
            self.refresh(frozen=True)
            time.sleep(.025)
        weak = [r for r in rows if r['lateral_only'] and r['qd_cmd_rad_s_1'] != '']
        self.assertTrue(weak)
        # Identity camera pose and Jacobian make J1/J2 lateral and J3 axial.
        speeds = [math.hypot(r['qd_cmd_rad_s_1'], r['qd_cmd_rad_s_2']) for r in weak]
        self.assertGreater(max(speeds), .001)
        self.assertLessEqual(max(speeds), .040001)
        self.assertTrue(all(abs(r['qd_cmd_rad_s_3']) < 1e-8 for r in weak))
        self.assertTrue(all(r['qd_motor_rad_s_1'] == '' for r in weak))

    def test_hand_loss_keeps_follow_enabled_and_accepts_new_position(self):
        self.refresh(); self.commands.put(True)
        self.wait_for(lambda: self.status['active'])
        with self.lock:
            self.observation.position_cam = None
        self.refresh(visible=False)
        time.sleep(.35)
        self.assertTrue(self.control.following)
        self.assertGreater(self.robot.holds, 0)
        with self.lock:
            self.observation.position_cam = [.15, 0., .35]
        self.refresh()
        self.wait_for(lambda: self.status['active'])
        self.assertTrue(self.control.following)

    def test_frozen_depth_does_not_trigger_added_loss_gate(self):
        self.refresh(); self.commands.put(True)
        self.wait_for(lambda: self.status['active'])
        for _ in range(12):
            self.refresh(frozen=True); time.sleep(.025)
        self.assertTrue(self.control.following)
        self.assertTrue(self.status['active'])
        self.assertNotIn('深度估算', self.status['error'])

    def test_stale_observation_holds_without_locking_follow(self):
        self.refresh(); self.commands.put(True)
        self.wait_for(lambda: self.status['active'])
        with self.lock:
            self.observation.observed_at = time.monotonic() - 1.
        time.sleep(.35)
        self.assertTrue(self.control.following)
        self.assertFalse(self.status['active'])
        self.refresh()
        self.wait_for(lambda: self.status['active'])
        self.assertTrue(self.control.following)

    def test_frozen_lateral_jump_holds_joints_until_three_fresh_observations(self):
        rows = []
        self.context.diag_recorder = types.SimpleNamespace(log=rows.append)
        self.context.stationary_joint_hold = False
        self.refresh()
        self.commands.put(True)
        self.wait_for(lambda: any(r['following'] for r in rows))
        start = rows[-1]['target_x']

        def publish(x, frozen):
            with self.lock:
                self.observation.position_cam = [x, 0., .35]
                self.observation.frozen = frozen
                self.observation.sequence += 1
                self.observation.observed_at = time.monotonic()
                seq = self.observation.sequence
            self.wait_for(lambda: sum(r['seq'] == seq for r in rows) >= 2)
            return [r for r in rows if r['seq'] == seq]

        for x, frozen in [(-.156, True), (-.17, False), (-.18, False), (-.19, False),
                          (-.19, False), (.02, False), (.03, False)]:
            for row in publish(x, frozen):
                self.assertEqual(row['joint_speed'], 0.)
                self.assertAlmostEqual(row['target_x'], start)
                self.assertAlmostEqual(row['obs_x'], x)
                self.assertIn('深度跳变', row['error'])
        released = publish(.04, False)[0]
        self.assertAlmostEqual(released['target_x'], start)
        self.assertNotIn('深度跳变', released['error'])
        self.assertTrue(self.control.following)

    def test_table_guard_still_trips_during_depth_recovery(self):
        self.refresh()
        self.commands.put(True)
        self.wait_for(lambda: self.status['active'])
        with self.lock:
            self.observation.position_cam = [-.156, .06, .35]
            self.observation.frozen = True
            self.observation.sequence += 1
        self.wait_for(lambda: '深度跳变' in self.status['error'])
        self.height = .22
        self.wait_for(lambda: not self.control.following and '桌面' in self.status['error'])

    def test_feedback_loss_still_latches_even_when_hand_is_lost(self):
        self.refresh(); self.commands.put(True)
        self.wait_for(lambda: self.status['active'])
        self.refresh(visible=False)
        self.feedback.available = False
        self.wait_for(lambda: not self.control.following and '反馈' in self.status['error'])
        self.feedback.available = True
        self.refresh(); time.sleep(.03)
        self.assertFalse(self.control.following)

    def test_short_cached_feedback_gap_holds_then_recovers_and_long_gap_latches(self):
        snapshot = self.feedback.snapshot
        def cached_snapshot():
            sample = snapshot()
            return {**sample, 'source': 'cache'} if sample else None
        self.feedback.snapshot = cached_snapshot
        self.refresh()
        self.commands.put(True)
        self.wait_for(lambda: self.status['active'])
        self.feedback.available = False
        self.wait_for(lambda: '等待关节反馈' in self.status['error'])
        self.assertTrue(self.control.following)
        self.assertFalse(self.status['active'])
        self.assertEqual(self.status['joint_speed'], 0.)
        self.feedback.available = True
        self.refresh()
        self.wait_for(lambda: self.status['active'])
        self.feedback.available = False
        self.wait_for(lambda: not self.control.following and '缺失' in self.status['error'])

    def test_invalid_target_never_commands_motion(self):
        with self.lock:
            self.observation.position_cam = [float('nan'), 0., .35]
        self.refresh(); self.commands.put(True)
        self.wait_for(lambda: not self.control.following and '无效' in self.status['error'])
        self.assertFalse(self.robot.commands)

    def test_rejected_camera_sample_never_becomes_a_servo_target(self):
        rows = []
        self.context.diag_recorder = types.SimpleNamespace(log=rows.append)
        # Inspect the KF target before a stationary world anchor can replace it.
        anchor = mock.patch('robot_follow.control.servo.camera_point_to_world',
                            return_value=np.zeros(3))
        anchor.start()
        self.addCleanup(anchor.stop)
        self.refresh()
        self.commands.put(True)
        self.wait_for(lambda: self.status['active'])
        with self.lock:
            self.observation.position_cam = [.41, 0., .35]
            self.observation.observed_at = time.monotonic()
            self.observation.sequence += 1
            rejected = self.observation.sequence
        self.wait_for(lambda: sum(r['seq'] == rejected for r in rows) >= 2)
        for r in [row for row in rows if row['seq'] == rejected]:
            self.assertAlmostEqual(r['obs_x'], .41)
            self.assertAlmostEqual(r['target_x'], .03)
        for _ in range(2):
            self.refresh()
            self.wait_for(lambda: self.context.servo_state.kf_last_seq == self.observation.sequence)
        self.assertAlmostEqual(self.context.kf.position()[0], .41)

    def test_startup_gesture_may_start_only_before_a_pause(self):
        self.refresh(); self.commands.put('gesture')
        self.wait_for(lambda: self.control.following)
        self.commands.put(False)
        self.wait_for(lambda: not self.control.following)
        self.refresh(); self.commands.put('gesture')
        time.sleep(.04)
        self.assertFalse(self.control.following)

    def exercise_boundary(self, move, kinematics=None):
        self.context.boundary_home_speed = 12.
        self.context.home_joint_pos = np.array([.2, 0., 0., 0., 0., 0.])
        self.robot.q_max = -self.robot.q_min
        self.robot.move_to_joints = mock.Mock(side_effect=move)
        if kinematics is not None:
            self.context.compute_tcp_fk_and_jacobian = kinematics
        with mock.patch('robot_follow.control.servo.horizontal_radial_soft_wall',
                        side_effect=lambda p, v, r: (v, True)):
            self.refresh()
            self.commands.put(True)
            self.wait_for(lambda: 'HOME' in self.status['error']
                          and not self.control.returning_home)
        self.assertFalse(self.control.following)
        self.assertEqual(self.control.gesture_start_allowed, '已返回 HOME' in self.status['error'])

    def test_outward_braking_uses_feedback_and_leaves_inward_motion_available(self):
        from robot_follow.control.boundary_home import workspace_braking
        settings = ServoSettings.from_configuration(FollowConfiguration())
        cmd, actual = np.array([.20, -.05, .4]), np.array([.20, -.085, .4])
        scale, reason = workspace_braking(cmd, actual, [0., -.2, 0.], settings)
        self.assertLess(scale, .5)
        self.assertEqual(reason, 'Y下限')
        self.assertEqual(workspace_braking(cmd, actual, [0., .2, 0.], settings), (1., ''))
        p = np.array([.29, .29, .4])
        self.assertEqual(workspace_braking(p, p, [.15, .15, 0.], settings)[1], '水平半径')

    def test_wall_returns_to_selected_home_once_and_waits(self):
        def move(goal, **opts):
            np.testing.assert_array_equal(goal, self.context.home_joint_pos)
            self.assertTrue(opts['synchronized_home'])
            self.assertFalse(opts['cancel_requested']())
            self.robot.q = goal.copy()
        self.exercise_boundary(move)
        self.robot.move_to_joints.assert_called_once()
        self.assertIn('已返回 HOME', self.status['error'])
        self.assertIsNotNone(self.control.boundary_arrived_at)
        self.assertTrue(self.control.gesture_start_allowed)

    def exercise_return_feedback_gap(self, gap_duration, *, cancel=False, drift=False, repeat=False):
        snapshot = self.feedback.snapshot
        self.feedback.cached = True
        blocked_until = 0.
        held_at_gap = []
        def read():
            if time.monotonic() < blocked_until:
                if cancel and held_at_gap and self.robot.holds > held_at_gap[-1]:
                    self.commands.put(False)
                return None
            return snapshot()
        self.feedback.snapshot = read

        def move(goal, **options):
            nonlocal blocked_until
            if repeat or not held_at_gap:
                held_at_gap.append(self.robot.holds)
                blocked_until = time.monotonic() + gap_duration
                if drift:
                    self.height = .225
                if repeat:
                    options['read_actual_joints']()  # Feedback can expire during arrival confirmation.
                elif options['cancel_requested']():
                    raise InterruptedError('取消')
            else:
                self.assertGreater(self.robot.holds, held_at_gap[-1])
                self.assertGreaterEqual(time.monotonic() - blocked_until, .15)
                self.robot.q = goal.copy()
        self.exercise_boundary(move)

    def test_return_replans_after_brief_cached_feedback_gap(self):
        self.exercise_return_feedback_gap(.06)
        self.assertEqual(self.robot.move_to_joints.call_count, 2)
        self.assertIn('已返回 HOME', self.status['error'])

    def test_three_cache_gaps_while_held_allow_one_checked_return(self):
        self.feedback.cached = True
        snapshot = self.feedback.snapshot
        calls = 0
        last_gap = None
        def read():
            nonlocal calls, last_gap
            if self.control.returning_home:
                calls += 1
                if calls in (2, 5, 8):
                    last_gap = time.monotonic()
                    return None
            return snapshot()
        self.feedback.snapshot = read
        def move(goal, **options):
            self.assertGreaterEqual(time.monotonic() - last_gap, .15)
            self.assertFalse(options['cancel_requested']())
            self.robot.q = goal.copy()
        self.exercise_boundary(move)
        self.robot.move_to_joints.assert_called_once()
        self.assertIn('已返回 HOME', self.status['error'])

    def test_missing_cache_while_held_never_starts_return(self):
        self.feedback.cached = True
        snapshot = self.feedback.snapshot
        self.feedback.snapshot = lambda: None if self.control.returning_home else snapshot()
        self.exercise_boundary(None)
        self.robot.move_to_joints.assert_not_called()
        self.assertIn('150 ms', self.status['error'])

    def exercise_preflight_gap(self, duration, *, shift=False):
        from robot_follow.control import boundary_home
        self.feedback.cached = True
        snapshot = self.feedback.snapshot
        check = boundary_home.check_return_position
        gap_start = None
        planned_from = []
        def preflight(point, lo, hi, radius, source):
            nonlocal gap_start
            check(point, lo, hi, radius, source)
            if source == '指令预检':
                planned_from.append(self.robot.q[0])
            if source == '反馈预检' and gap_start is None:
                gap_start = time.monotonic()
        def read():
            nonlocal shift
            if gap_start is not None:
                if time.monotonic() < gap_start + duration:
                    return None
                if shift:
                    self.robot.q[0] = .05
                    shift = False
            return snapshot()
        self.feedback.snapshot = read
        def move(goal, **opts):
            self.assertGreaterEqual(time.monotonic() - gap_start, duration + .15)
            self.assertFalse(opts['cancel_requested']())
            self.robot.q = goal.copy()
        with mock.patch.object(boundary_home, 'check_return_position', side_effect=preflight):
            self.exercise_boundary(move)
        return planned_from

    def test_preflight_gap_settles_then_dispatches_once(self):
        self.exercise_preflight_gap(.03)
        self.robot.move_to_joints.assert_called_once()
        self.assertIn('已返回 HOME', self.status['error'])

    def test_preflight_gap_checks_path_again_if_arm_drifted(self):
        starts = self.exercise_preflight_gap(.03, shift=True)
        self.assertIn(.05, starts)
        self.robot.move_to_joints.assert_called_once()
        self.assertIn('已返回 HOME', self.status['error'])

    def test_preflight_gap_without_recovery_never_moves(self):
        self.exercise_preflight_gap(.25)
        self.robot.move_to_joints.assert_not_called()
        self.assertIn('150 ms', self.status['error'])

    def test_return_stays_held_after_persistent_cache_gap(self):
        self.exercise_return_feedback_gap(.25)
        self.robot.move_to_joints.assert_called_once()
        self.assertIn('150 ms', self.status['error'])

    def test_return_repeated_gaps_do_not_restart_indefinitely(self):
        self.exercise_return_feedback_gap(.01, repeat=True)
        self.assertEqual(self.robot.move_to_joints.call_count, 3)
        self.assertIn('重复中断', self.status['error'])

    def test_return_rechecks_floor_after_feedback_recovers(self):
        self.exercise_return_feedback_gap(.03, drift=True)
        self.robot.move_to_joints.assert_called_once()
        self.assertIn('桌面高度', self.status['error'])

    def test_operator_cancellation_wins_during_return(self):
        self.exercise_return_feedback_gap(.06, cancel=True)
        self.robot.move_to_joints.assert_called_once()
        self.assertIn('取消', self.status['error'])

    def test_return_refuses_path_that_dips_below_table(self):
        def fk(robot, q):
            height = .21 if .08 < q[0] < .12 else .31
            return np.array([.1, 0., height]), np.eye(3), np.eye(6)
        self.exercise_boundary(None, fk)
        self.robot.move_to_joints.assert_not_called()
        self.assertIn('路径', self.status['error'])

    def test_pause_interrupts_boundary_return_even_with_a_queued_start(self):
        def move(goal, **opts):
            self.commands.put(False)
            self.commands.put(True)
            self.assertTrue(opts['cancel_requested']())
            raise InterruptedError('取消')
        self.exercise_boundary(move)
        self.assertIn('取消', self.status['error'])

    def test_downward_request_near_table_starts_home_before_hard_floor(self):
        self.height = .239
        self.context.boundary_home_speed = 10.
        self.robot.q_max = -self.robot.q_min
        self.robot.move_to_joints = mock.Mock()
        with mock.patch('robot_follow.control.servo.camera_velocity_to_tcp',
                        return_value=np.array([0., 0., -.04, 0., 0., 0.])):
            self.refresh()
            self.commands.put(True)
            self.wait_for(lambda: '已返回 HOME' in self.status['error'])
        self.robot.move_to_joints.assert_called_once()
        self.assertFalse(self.control.following)

    def test_floor_boundary_holds_without_joint_command(self):
        self.height = .22
        self.refresh(); before = len(self.robot.commands); self.commands.put(True)
        self.wait_for(lambda: not self.control.following and '桌面' in self.status['error'])
        self.assertEqual(len(self.robot.commands), before)
        self.assertGreater(self.robot.holds, 0)

    def test_hold_failure_latches_visible_fault_without_restarting(self):
        rows = []
        self.context.live_publisher = types.SimpleNamespace(due=lambda _now: False, offer=rows.append)
        with mock.patch.object(self.robot, 'hold', side_effect=RuntimeError('CAN failure')):
            self.wait_for(lambda: '保持失败' in self.status['error'])
            self.wait_for(lambda: bool(rows))
            self.assertFalse(self.control.following)
            self.assertFalse(self.control.gesture_start_allowed)
            self.assertTrue(self.control.servo_failed)
            self.assertTrue(self.thread.is_alive())
            self.commands.put(True)
            time.sleep(.04)
            self.assertFalse(self.control.following)
            from web.telemetry import state_from_row
            row = {key: str(value) for key, value in rows[-1].items()}
            state = state_from_row('.', row, 0.)
            self.assertTrue(state['servo_failed'])
            self.assertIn('硬件急停', state['error'])


class PhaseTelemetryTests(unittest.TestCase):
    def test_home_and_return_use_labeled_command_angles(self):
        rows = []
        robot = FakeRobot()
        robot.get_gripper_deg = lambda: 145.2
        robot.get_gripper_command_deg = lambda: robot.gripper_command
        robot.gripper_command = 145.2
        publisher = types.SimpleNamespace(offer=rows.append)
        phase = PhaseTelemetry(robot, publisher, period=.005, gripper_bounds=(5.2, 285.2)).start()
        try:
            phase.set_phase('home'); time.sleep(.03)
            phase.set_phase(None); time.sleep(.02)
            boundary = len(rows); time.sleep(.02)
            self.assertEqual(len(rows), boundary)
            robot.q[:] = 1.
            robot.gripper_command = 35.2
            phase.set_phase('return'); time.sleep(.03)
        finally:
            phase.close()
        self.assertTrue(any(r['phase'] == 'home' for r in rows))
        returns = [r for r in rows if r['phase'] == 'return']
        self.assertTrue(returns)
        self.assertEqual(returns[-1]['q_cmd_1'], 1.)
        self.assertEqual(returns[-1]['fb_valid'], 0)
        self.assertEqual(returns[-1]['gripper_cmd_deg'], 35.2)
        self.assertEqual(returns[-1]['gripper_open_deg'], 285.2)


if __name__ == '__main__':
    unittest.main()
