"""Hardware-free checks for the tabletop guard and deliberate startup."""
import math
import queue
import threading
import time
import types
import unittest
from unittest import mock
from pathlib import Path

import numpy as np

from robot_follow.configuration.follow import FollowConfiguration
from robot_follow.control.components import ServoComponents
from robot_follow.control.depth_recovery import DepthTargetRecovery
from robot_follow.control.guards import apply_stationary_joint_hold, pause_runtime_workspace
from robot_follow.control.servo import ServoContext, ServoSettings, _check_empty_scene, run_servo_loop
from robot_follow.control.table_safety import feedback_error, limit_downward_velocity, trajectory_downward_cap
from robot_follow.perception.start_gesture import OpenPalmStartGate, is_open_palm
from robot_follow.runtime.control import RunControl
from robot_follow.perception.palm_identity import Palm, PalmIdentity
from robot_follow.runtime.observation import TargetObservation
from robot_follow.runtime.telemetry import PhaseTelemetry


class EmptySceneTests(unittest.TestCase):
    def setUp(self):
        self.control = RunControl(following=True)
        self.context = types.SimpleNamespace(control=self.control, observation=TargetObservation(),
                                             web_commands=queue.SimpleQueue(), follow_enabled=True,
                                             control_status={})

    def empty_frames(self, count):
        for frame in range(count):
            stamp = 10. + frame / 20.
            self.control.observe_hands(0, stamp, stamp + .03)

    def check(self, now, waiting=False):
        with mock.patch('robot_follow.control.servo.time.monotonic', return_value=now):
            _check_empty_scene(self.context, waiting)

    def test_only_a_fresh_empty_capture_at_five_seconds_requests_shutdown(self):
        self.empty_frames(100)
        self.check(15.03)
        self.assertFalse(self.control.quit_requested.is_set())
        self.assertIn('秒后自动回零', self.context.control_status['error'])
        self.control.observe_hands(0, 15., 15.03)
        self.check(15.04)
        self.assertTrue(self.control.quit_requested.is_set())
        self.assertFalse(self.control.following or self.control.gesture_start_allowed)

    def test_any_hand_invalid_capture_or_stalled_vision_cancels_countdown(self):
        for count, stamp, now in [(1, 15., 15.03), (2, 15., 15.03), (None, 15., 15.03),
                                  (0, 15., 15.20), (0, 15.4, 15.43)]:
            self.empty_frames(100)
            self.control.observe_hands(count, stamp, now)
            self.check(now)
            self.assertFalse(self.control.quit_requested.is_set())
        self.empty_frames(101)
        self.check(16.)
        self.assertIsNone(self.control.last_empty_frame)
        self.assertFalse(self.control.quit_requested.is_set())

    def test_pause_and_feedback_protection_preempt_return(self):
        self.empty_frames(101)
        self.context.web_commands.put(False)
        self.check(15.03)
        self.assertFalse(self.control.quit_requested.is_set())
        self.context.web_commands.get_nowait()
        self.control.following = False
        self.check(15.04)
        self.assertIsNone(self.control.last_empty_frame)
        self.control.following = True
        self.empty_frames(101)
        self.check(15.04, waiting=True)
        self.assertIsNone(self.control.last_empty_frame)
        self.assertFalse(self.control.quit_requested.is_set())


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

    def test_joint_ramp_converges_to_table_limit_from_either_height(self):
        self.assertAlmostEqual(trajectory_downward_cap(-.05, .312, .4), .15)
        self.assertAlmostEqual(trajectory_downward_cap(-.05, .4, .306), .10)
        self.assertAlmostEqual(trajectory_downward_cap(-.05, .3, .4), .05)
        self.assertEqual(trajectory_downward_cap(.1, .4, .29), 0.)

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
    def test_305_resumes_on_first_measured_frame_while_palm_keeps_moving(self):
        neutral = np.array([0., 0., .35])
        gate = DepthTargetRecovery(neutral, allow_new_position=True)
        start = neutral + [.02, 0., 0.]
        gate.apply(start, 1., trusted=True)
        palm = np.array([-.18, .07, .43])
        gate.update(palm, True, True, 1, .03)
        gate.update(palm, True, False, 2, .06, bridged=True)
        gate.update(palm + [0., 0., .50], True, False, 3, .09)
        self.assertTrue(gate.holding)
        weight = gate.update(palm, True, False, 4, .12)
        self.assertFalse(gate.holding)
        np.testing.assert_allclose(gate.apply(palm, weight, True), start)
        palm += [.03, 0., 0.]
        weight = gate.update(palm, True, False, 5, .22)
        np.testing.assert_allclose(gate.apply(palm, weight, True), (start + palm) / 2)
        weight = gate.update(palm, True, False, 6, .33)
        np.testing.assert_allclose(gate.apply(palm, weight, True), palm)

    def test_measured_single_palm_restarts_on_correct_side_after_frozen_depth(self):
        neutral = np.array([0., 0., .40])
        gate = DepthTargetRecovery(neutral, allow_new_position=True)
        gate.apply(neutral + [.09, 0., 0.], 1., trusted=True)
        palm = neutral - [.08, 0., 0.]
        self.assertEqual(gate.update(palm, True, True, 1, .03), 0.)
        self.assertEqual(gate.update(palm, True, False, 2, .06, bridged=True), 0.)
        self.assertTrue(gate.holding)
        weight = gate.update(palm, True, False, 3, .09, first_step_s=.01)
        self.assertFalse(gate.holding)
        self.assertGreater(weight, 0.)
        self.assertLess(weight, 1.)
        np.testing.assert_allclose(gate.apply(palm, weight, trusted=True), palm)
        self.assertEqual(gate.update(palm, True, False, 4, .30, first_step_s=.01), 1.)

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

    def test_j5_fault_latches_against_gesture_and_explicit_restart(self):
        snapshot = self.feedback.snapshot
        self.feedback.snapshot = lambda: dict(snapshot(), j5_fault_code=4)
        self.commands.put(True)
        self.wait_for(lambda: self.control.servo_failed)
        self.assertIn('J5', self.status['error'])
        self.assertIn('故障码 4', self.status['error'])
        self.feedback.snapshot = snapshot
        self.commands.put('gesture')
        self.commands.put(True)
        time.sleep(.04)
        self.assertFalse(self.control.following)
        self.assertFalse(self.control.gesture_start_allowed)
        self.assertEqual(self.robot.commands, [])

    def test_boundary_cannot_rearm_if_j5_does_not_reach_goal(self):
        snapshot = self.feedback.snapshot
        def move(goal, **opts):
            self.robot.q = goal.copy()
            def misaligned():
                sample = snapshot()
                sample['actual'][4] += math.radians(4.)
                return sample
            self.feedback.snapshot = misaligned
        self.exercise_boundary(move)
        self.assertTrue(self.control.servo_failed)
        self.assertIn('J5 未到达 HOME', self.status['error'])
        self.assertIsNone(self.control.boundary_arrived_at)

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

    def test_fast_reversal_through_centre_and_immediate_overlap_hold(self):
        # Virtual 100 Hz servo, 25 Hz camera. Integrate the command as an ideal
        # translation and supply the camera-relative palm back to the worker.
        self.stop.set()
        self.thread.join(2)
        cfg = FollowConfiguration()
        profile = cfg.load_follow_cfg(Path(__file__).resolve().parents[1] / 'config/follow.yaml')
        profile['follow'].update(position_deadband=.03, deadband_hysteresis=5/3)
        cfg.apply_follow_cfg(profile)
        parts = ServoComponents.from_configuration(cfg, bearing_depth=True)
        ctx = self.context
        ctx.kf, ctx.fast_start = parts.target_filter, parts.fast_start
        ctx.stabilize_palm = ctx.allow_new_palm_position = True
        ctx.lambda_gain_xyz = np.full(3, 2.1)
        ctx.max_vel_cart = .4
        ctx.control.following = True
        ctx.compute_tcp_fk_and_jacobian = lambda r, q: (np.array([.1+q[0], .12, .34]), np.eye(3), np.eye(6))
        rows, identity = [], PalmIdentity()
        ctx.diag_recorder = types.SimpleNamespace(log=rows.append)
        def clock():
            return 10. + len(rows) * .01
        def tick():
            i = len(rows)
            if i >= 225:
                return True
            if i:
                self.robot.q[0] += .01 * float(rows[-1]['qd_cmd_rad_s_1'] or 0.)
            if i % 4 == 0:
                stamp = clock() - .025
                x = .1 * (1 - 2*abs((max(0., stamp-10.4)/.48 + .5) % 2 - 1)) - self.robot.q[0]
                p = Palm(0, np.array([.5 + x*1.65, .375]), .17, 'Right', .35)
                identity.select([p], 1, stamp)
                track = dict(x3d=x, y3d=0., z3d=.35, lost=0, measured_palm=p, measured_point=[x, 0., .35])
                if i == 112:
                    track = dict(lost=1)
                other = Palm(1, p.xy.copy(), .17, 'Left', .35)
                self.observation.publish(track, observed_at=stamp, arrived_at=stamp, published_at=clock(),
                                         hardware_time=False, ambiguous_palms=(p, other) if i >= 204 else ())
            return False
        ctx.stop_ctrl = types.SimpleNamespace(is_set=tick, wait=lambda delay: None)
        ctx.feedback_sampler = types.SimpleNamespace(snapshot=lambda: dict(
            time=clock(), read_ms=.5, actual=self.robot.q.copy(), command=self.robot.q.copy()))
        from robot_follow.control.servo import _run_servo_loop
        with mock.patch('robot_follow.control.servo.time', types.SimpleNamespace(monotonic=clock)):
            _run_servo_loop(ctx, ServoSettings.from_configuration(cfg))
        speed = np.array([float(r['qd_cmd_rad_s_1'] or 0.) for r in rows])
        self.assertTrue(np.all(speed[:40] == 0.))
        for turn, direction in ((64, -1), (112, 1), (160, -1)):
            self.assertGreater(np.max(direction * speed[turn:turn+22]), .015)
        self.assertLessEqual(np.count_nonzero(speed[65:200] == 0.), 5)
        self.assertLessEqual(np.max(abs(speed)), ctx.max_vel_cart)
        self.assertGreater(abs(speed[203]), .01)
        self.assertTrue(any(row['image_xy_active'] for row in rows[40:204]))
        self.assertFalse(any(row['image_xy_active'] for row in rows[112:116]))
        for row in rows[204:]:
            self.assertEqual(row['image_xy_active'], 0)
            self.assertEqual(row['identity_decision'], 'ambiguous_owner')
            self.assertEqual(row['joint_speed'], 0.)
            self.assertEqual(row['lateral_weight'], 0.)

    def test_slow_single_palm_keeps_xyz_position_control_and_deadband_hysteresis(self):
        from robot_follow.control.servo import _run_servo_loop

        self.stop.set()
        self.thread.join(2)
        cfg = FollowConfiguration()
        profile = cfg.load_follow_cfg(Path(__file__).resolve().parents[1] / 'config/follow.yaml')
        profile['follow'].update(position_deadband=.03, deadband_hysteresis=5/3)
        cfg.apply_follow_cfg(profile)
        parts = ServoComponents.from_configuration(cfg, bearing_depth=True)
        ctx = self.context
        ctx.kf, ctx.fast_start = parts.target_filter, parts.fast_start
        ctx.stabilize_palm = ctx.allow_new_palm_position = ctx.control.following = True
        # Simulate a slow hand with a fixed camera. A stale client requesting
        # joint hold must not suppress single-palm position feedback either.
        ctx.stationary_joint_hold = True
        rows, identity = [], PalmIdentity()
        ctx.diag_recorder = types.SimpleNamespace(log=rows.append)
        direction = np.array([2., -2., 1.]) / 3.
        # At 25 Hz every step is 1 mm or less. The same 40 mm error is
        # inside the band on departure and outside it on the way back.
        distances = np.interp(np.arange(200), [0, 10, 50, 62, 87, 104, 129, 142, 167, 199],
                              [0., 0., .04, .04, .065, .065, .04, .04, .015, .015])

        def clock():
            return 10. + len(rows) * .01

        def tick():
            frame, repeat = divmod(len(rows), 4)
            if frame == len(distances):
                return True
            if not repeat:
                stamp = clock() - .02
                xyz = direction * distances[frame] + [0., 0., ctx.desired_depth]
                x, y, z = xyz
                palm = Palm(0, [.5, .35] + xyz[:2], .06/z, 'Left', z)
                identity.select([palm], 1, stamp)
                track = dict(lost=0, x3d=x, y3d=y, z3d=z, measured_point=xyz, measured_palm=palm)
                self.observation.publish(track, observed_at=stamp, arrived_at=stamp,
                                         published_at=clock(), hardware_time=False)
            return False

        ctx.stop_ctrl = types.SimpleNamespace(is_set=tick, wait=lambda delay: None)
        ctx.feedback_sampler = types.SimpleNamespace(snapshot=lambda: dict(
            time=clock(), read_ms=.5, actual=self.robot.q.copy(), command=self.robot.q.copy()))
        with mock.patch('robot_follow.control.servo.time', types.SimpleNamespace(monotonic=clock)):
            _run_servo_loop(ctx, ServoSettings.from_configuration(cfg))
        self.assertTrue(all(r['solo_follow'] and not r['hold_latch']
                            and not r['stationary_joint_hold'] for r in rows))
        self.assertTrue(all(r['joint_speed'] > 0. for r in rows if not r['in_deadband']))
        for row in rows[56*4:62*4] + rows[181*4:]:
            self.assertEqual(row['in_deadband'], 1)
            self.assertEqual(row['joint_speed'], 0.)
        for row in rows[96*4:104*4] + rows[135*4:142*4]:
            self.assertEqual(row['in_deadband'], 0)
            self.assertEqual(row['ff_moving'], 0)
            self.assertEqual(row['motion_mode'], 'following')
            for joint, sign in enumerate(direction, 1):
                self.assertGreater(sign * row[f'qd_cmd_rad_s_{joint}'], 0.)

    def test_first_solo_frame_steers_to_new_palm_and_restarts_pinch_history(self):
        from robot_follow.control.gripper import GripperMapper
        from robot_follow.control.servo import _run_servo_loop

        self.stop.set()
        self.thread.join(2)
        cfg = FollowConfiguration()
        cfg.apply_follow_cfg(cfg.load_follow_cfg(Path(__file__).resolve().parents[1] / 'config/follow.yaml'))
        parts = ServoComponents.from_configuration(cfg, bearing_depth=True)
        ctx = self.context
        ctx.kf, ctx.fast_start = parts.target_filter, parts.fast_start
        ctx.stabilize_palm = ctx.allow_new_palm_position = ctx.control.following = True
        ctx.stationary_joint_hold = False  # Depth and identity holds must still work.
        ctx.owner_gripper = GripperMapper(
            closed_px=20., open_px=200., closed_deg=0., open_deg=100., initial_deg=0.,
            filter_mode='ema', smoothing=1., deadband=2., hold_while_moving=False,
            euro_filter=lambda x: x, palm_ratio_range=(.18, .9))
        rows, grip = [], []
        self.robot.set_gripper_deg = lambda deg: grip.append((len(rows) // 4, deg))
        ctx.diag_recorder = types.SimpleNamespace(log=rows.append)
        identity = PalmIdentity()
        # Four servo ticks per camera frame. Both hands are present on frame
        # 3, then the second becomes the only hand. Frame 10 is an overlap.
        def clock():
            return 10. + len(rows) * .01

        def tick():
            frame, repeat = divmod(len(rows), 4)
            if frame == 20:
                return True
            if repeat:
                return False
            left = 4 <= frame <= 6 or 11 <= frame <= 16
            x = .13 if left else -.12 if 7 <= frame <= 10 else 0.
            z = .47 if left else .35
            p = Palm(0, np.array([.5 + 1.5*x, .36]), .06/z, 'Left' if left else 'Right', z)
            palms = [p]
            if frame in (3, 10):
                xy = np.array([.695, .36]) if frame == 3 else p.xy.copy()
                palms.append(Palm(1, xy, .13, 'Left', .47 if frame == 3 else z))
            stamp = clock() - .02
            identity.recovery_palm = self.observation.recovery_palm
            identity.recovery_rival = self.observation.recovery_rival
            self.assertEqual(identity.select(palms, len(palms), stamp), 0)
            if frame == 11:
                track = dict(lost=0, x3d=x, y3d=0., z3d=.35, z3d_frozen=True)
            else:
                track = dict(lost=0, x3d=x, y3d=0., z3d=z, measured_palm=p, other_palm=identity.other,
                             measured_point=(x, 0., z))
            self.observation.publish(track, observed_at=stamp, arrived_at=stamp, published_at=clock(),
                                     hardware_time=False, ambiguous_palms=identity.ambiguous_palms)
            world = [types.SimpleNamespace(x=.5, y=.5, z=0.) for _ in range(21)]
            world[9].y += .08
            world[8].x += .008 if left else .08
            self.observation.publish_pinch((stamp, p, 30., world, world))
            return False

        ctx.stop_ctrl = types.SimpleNamespace(is_set=tick, wait=lambda delay: None)
        ctx.feedback_sampler = types.SimpleNamespace(snapshot=lambda: dict(
            time=clock(), read_ms=.5, actual=self.robot.q.copy(), command=self.robot.q.copy()))
        with mock.patch('robot_follow.control.servo.time', types.SimpleNamespace(monotonic=clock)):
            _run_servo_loop(ctx, ServoSettings.from_configuration(cfg))

        # Two detected palms must not inherit single-palm positioning even
        # when the current hand can be distinguished from the second one.
        for row in rows[12:16]:
            self.assertFalse(row['solo_follow'])
            self.assertTrue(row['stationary_joint_hold'])
        for frame, x, z in ((4, .13, .47), (7, -.12, .35), (12, .13, .47)):
            row = rows[4*frame]
            self.assertEqual(row['identity_decision'], 'solo_acquired')
            self.assertEqual(row['motion_mode'], 'following')
            self.assertEqual(row['stationary_joint_hold'], 0)
            self.assertEqual(row['hold_latch'], 0)
            self.assertAlmostEqual(row['target_x'], x)
            self.assertAlmostEqual(row['target_z'], z)
            self.assertAlmostEqual(row['kv_x'], 0.)
            self.assertGreater(row['qd_cmd_rad_s_1'] * x, 0.)
            self.assertTrue(all(r['new_obs'] == 0 for r in rows[4*frame+1:4*frame+4]))
            self.assertTrue(all(r['qd_cmd_rad_s_1'] * x > 0 for r in rows[4*frame:4*frame+12]))
        for row in rows[40:48]:
            self.assertEqual(row['joint_speed'], 0.)
            self.assertEqual(row['stationary_joint_hold'], 1)
            self.assertIn('深度' if row['frozen'] else '请只显示一只手', row['error'])
        self.assertTrue(all(r['joint_speed'] == 0. for r in rows[68:]))
        self.assertTrue(all(r['following'] for r in rows))
        # No pinch from the previous hand may count toward the new median.
        self.assertEqual(grip, [(2, 100.), (6, 0.), (9, 100.), (14, 0.), (19, 100.)])

    def test_ekf_keeps_confirmation_when_detection_count_is_unknown(self):
        # Palm.solo stays false. A missing second descriptor alone must
        # never activate immediate handover or release an ambiguous pair.
        self.stop.set()
        self.thread.join(2)
        self.stop.clear()
        cfg = FollowConfiguration()
        cfg.apply_follow_cfg(cfg.load_follow_cfg(Path(__file__).resolve().parents[1] / 'config/follow.yaml'))
        parts = ServoComponents.from_configuration(cfg, bearing_depth=True)
        self.context.kf, self.context.fast_start = parts.target_filter, parts.fast_start
        self.context.stabilize_palm = True
        self.context.allow_new_palm_position = True
        self.context.stationary_joint_hold = False
        mapper = self.context.owner_gripper = mock.Mock()
        mapper.update_from_hand.return_value = True
        mapper.candidate.return_value = 20.
        self.robot.set_gripper_deg = mock.Mock()
        owner_track, rival_track = object(), object()
        rows = []
        self.context.diag_recorder = types.SimpleNamespace(log=rows.append)
        self.thread = threading.Thread(target=run_servo_loop,
                                       args=(self.context, ServoSettings.from_configuration(cfg)))
        self.thread.start()
        self.commands.put(True)

        def publish(x, depth=.35, *, bridged=False, frozen=False):
            with self.lock:
                self.observation.position_cam = [x, 0., depth]
                palm = Palm(0, np.array([.5 + x, .3]), .1, 'Right', depth)
                palm.visual_track = rival_track if x < 0 else owner_track
                self.observation.measured_palm = None if frozen else palm
                self.observation.bridged = bridged
                self.observation.frozen = frozen
                self.observation.observed_at = time.monotonic()
                sample = (self.observation.observed_at, palm, 12., (), ())
                self.observation.publish_pinch(None if bridged else sample)
                self.observation.sequence += 1
                seq = self.observation.sequence
            self.wait_for(lambda: sum(r['seq'] == seq for r in rows) >= 2)
            return rows[-1]

        owner = publish(.03)
        self.assertTrue(owner['following'])
        self.robot.set_gripper_deg.assert_called_once_with(20.)
        publish(.03, frozen=True)
        self.assertEqual(self.robot.set_gripper_deg.call_count, 2)
        publish(-.17, .42, frozen=True)
        self.assertEqual(self.robot.set_gripper_deg.call_count, 2)
        # A short burst must recover immediately on the next good measurement.
        for _ in range(5):
            self.assertNotIn('请只显示一只手', publish(-.17, .42)['error'])
        self.assertEqual(self.robot.set_gripper_deg.call_count, 2)
        self.assertNotIn('请只显示一只手', publish(.03)['error'])
        for count in range(1, 10):
            row = publish(-.17, .42)
            self.assertAlmostEqual(row['target_x'], .03)
            self.assertEqual('请只显示一只手' in row['error'], count >= 6)
            if count >= 6:
                self.assertEqual(row['joint_speed'], 0.)
                self.assertEqual(row['stationary_joint_hold'], 1)
        for x, depth, bridged, frozen in [
            (.03, .44, False, False), (.03, .35, True, False),
            (.03, .35, False, False), (.03, .35, False, True),
            (.03, .35, False, False), (.031, .35, False, False),
        ]:
            row = publish(x, depth, bridged=bridged, frozen=frozen)
            self.assertIn('深度' if bridged or frozen else '请只显示一只手', row['error'])
            self.assertEqual(row['joint_speed'], 0.)
        self.assertEqual(self.robot.set_gripper_deg.call_count, 3)
        self.assertNotIn('请只显示一只手', publish(.032)['error'])
        self.assertEqual(self.robot.set_gripper_deg.call_count, 4)
        restored = next(i for i, row in enumerate(rows) if row['seq'] == self.observation.sequence)
        self.assertEqual(rows[restored]['identity_decision'], 'confirmed_return')
        self.assertGreaterEqual(rows[restored]['identity_match_count'], 3)
        self.assertAlmostEqual(rows[restored]['target_x'], rows[restored-1]['target_x'])
        self.assertEqual(rows[restored]['joint_speed'], 0.)
        self.assertGreater(mapper.clear_observation.call_count, 6)
        self.assertTrue(self.control.following)
        self.assertAlmostEqual(self.context.kf.position()[0], .032)
        speeds = [publish(.032 + .003 * i)['joint_speed'] for i in range(1, 32)]
        self.assertGreater(max(speeds), 0.)

        last_command = self.robot.set_gripper_deg.call_count
        palm = self.observation.measured_palm
        with self.lock:
            self.observation.ambiguous_palms = (palm, Palm(1, palm.xy.copy(), .1, 'Left', .35))
        for _ in range(2):
            ambiguous = publish(.125, frozen=True)
            self.assertEqual(ambiguous['identity_decision'], 'ambiguous_owner')
            self.assertEqual(ambiguous['joint_speed'], 0.)
        with self.lock:
            self.observation.ambiguous_palms = ()
        for x in (.124, .123):
            self.assertEqual(publish(x)['joint_speed'], 0.)
        self.assertEqual(self.robot.set_gripper_deg.call_count, last_command)
        self.assertEqual(publish(.122)['identity_decision'], 'confirmed_return')
        self.assertEqual(self.robot.set_gripper_deg.call_count, last_command + 1)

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
        self.height = .234
        with mock.patch('robot_follow.control.servo.camera_velocity_to_tcp',
                        return_value=np.array([0., 0., -.04, 0., 0., 0.])):
            self.refresh()
            self.commands.put(True)
            self.wait_for(lambda: 'HOME' in self.status['error']
                          and not self.control.returning_home)
        self.assertFalse(self.control.following)
        self.assertEqual(self.control.gesture_start_allowed, '已返回 HOME' in self.status['error'])

    def test_side_wall_slides_then_reverses_without_home_or_gesture(self):
        self.context.boundary_home_speed = 12.
        self.context.compute_tcp_fk_and_jacobian = lambda robot, q: (
            np.array([.2, -.1, .34]), np.eye(3), np.eye(6))
        self.robot.move_to_joints = mock.Mock()
        self.observation.position_cam = [.14, -.11, .35]
        velocity = np.array([.04, -.08, .03, 0., 0., 0.])
        with mock.patch('robot_follow.control.servo.camera_velocity_to_tcp',
                        side_effect=lambda *args: velocity.copy()):
            self.refresh()
            self.commands.put(True)
            # Repeated motion releases the normal stationary-hand hold.
            for x in np.linspace(.14, .24, 9):
                self.observation.position_cam = [x, -.11, .35]
                self.refresh()
                time.sleep(.02)
            self.wait_for(lambda: self.robot.commands and self.robot.commands[-1][0] > .01)
            self.assertAlmostEqual(self.robot.commands[-1][1], 0.)
            self.assertGreater(self.robot.commands[-1][2], .01)
            self.assertTrue(self.control.following)
            velocity[1] = .08
            self.refresh()
            self.wait_for(lambda: self.robot.commands[-1][1] > .01)
        self.robot.move_to_joints.assert_not_called()
        self.assertTrue(self.control.following)
        self.assertFalse(self.control.gesture_start_allowed)

    def test_measured_pose_past_hard_wall_holds_even_when_command_inside(self):
        self.context.boundary_home_speed = 12.
        self.context.compute_tcp_fk_and_jacobian = lambda robot, q: (
            np.array([.2, -.16 if q[0] else -.09, .34]), np.eye(3), np.eye(6))
        snapshot = self.feedback.snapshot
        self.feedback.snapshot = lambda: dict(snapshot(), actual=np.array([.01, 0., 0., 0., 0., 0.]))
        self.refresh()
        self.commands.put(True)
        self.wait_for(lambda: '超出工作区' in self.status['error'])
        self.assertFalse(self.control.following)
        self.assertEqual(self.robot.commands, [])

    def test_table_returns_to_selected_home_once_and_waits(self):
        def move(goal, **opts):
            np.testing.assert_array_equal(goal, self.context.home_joint_pos)
            self.assertTrue(opts['synchronized_home'])
            self.assertIsNone(opts['actual_tolerance_deg'])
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
            height = .21 if .08 < q[0] < .12 else .234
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
            self.wait_for(lambda: self.status['active'])
            self.robot.move_to_joints.assert_not_called()
            self.height = .234
            self.refresh()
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
