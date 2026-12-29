import threading
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np

from robot_follow.runtime.gravity_session import GravitySession


class FakeRobot:
    def __init__(self):
        self.q = np.zeros(6)
        self.bad = False
        self.arm = SimpleNamespace(_send_mit_positions=Mock(), shutdown_started=False,
            target_lock=threading.RLock(), target_positions=[0.]*7, command_positions=[0.]*7,
            motor_count=7, motors=[SimpleNamespace(send_mit=Mock()) for _ in range(7)],
            config=SimpleNamespace(motors=[SimpleNamespace(kp=50., kd=3.) for _ in range(7)]),
            _io_lock_guard=lambda timeout: nullcontext())
        self.io = SimpleNamespace(arm=self.arm)
        self.joint_names = [f'joint{i}' for i in range(6)]
        self.model = SimpleNamespace(effortLimit=np.array([36.]*3 + [14.]*3),
            joints=[SimpleNamespace(idx_v=i) for i in range(6)],
            getJointId=lambda name: int(name[-1]))
        self.q_min, self.q_max = np.full(6, -2.), np.full(6, 2.)
        self.stop = Mock()
    def get_paced_feedback(self, event):
        if self.bad: raise TimeoutError('CAN lost')
        return self.q.copy(), self.q.copy()
    def is_stopping(self): return False
    def gravity_torque(self, q): return np.array([0., 1., 2., 1., 0., 0.])
    def tcp_pose_and_jacobian(self, q, offset): return np.array([.1, .1, .3]), None, np.eye(6)


class GravitySessionTests(unittest.TestCase):
    def setUp(self):
        self.robot = FakeRobot()
        self.time = 1.
        self.publisher = SimpleNamespace(offer=Mock())
        self.session = GravitySession(self.robot, self.publisher, clock=lambda: self.time)

    def test_commands_and_safe_handoff(self):
        original = self.robot.arm._send_mit_positions
        self.session.start()
        self.assertIsNot(self.robot.arm._send_mit_positions, original)
        self.time += .05
        self.robot.q[0] = .01
        self.session.step()
        self.robot.arm._send_mit_positions([0.]*7)
        self.assertEqual(self.robot.arm.motors[0].send_mit.call_count, 1)
        self.session.stop()
        self.assertIs(self.robot.arm._send_mit_positions, original)
        self.assertAlmostEqual(self.robot.arm.command_positions[0], .01)
        self.robot.stop.assert_called_once()

    def test_capture_ready_requires_a_window_of_stable_feedback(self):
        self.session.start()
        for _ in range(14):
            self.time += .05
            self.session.step()
        row = self.publisher.offer.call_args.args[0]
        self.assertEqual(row['gravity_state'], 'LOCKED')
        self.assertEqual(row['home_ready'], 1)
        self.robot.q[0] = .02
        self.time += .05
        self.session.step()
        self.assertEqual(self.publisher.offer.call_args.args[0]['home_ready'], 0)

    def test_feedback_failure_latches_fault_without_fabricating_stop_pose(self):
        self.session.start()
        self.robot.bad = True
        self.time += .05
        with self.assertRaises(TimeoutError): self.session.step()
        self.assertTrue(self.session.sender.fault.is_set())
        self.robot.arm._send_mit_positions([0.]*7)
        self.assertEqual(self.robot.arm.motors[0].send_mit.call_args.args[-1], 0.)
        with self.assertRaises(TimeoutError): self.session.stop()
        self.assertTrue(self.session.attached)
        self.robot.stop.assert_not_called()

    def cached_session(self):
        self.sequence = [1] * 6
        self.robot.read_teaching_feedback = lambda **kw: (
            self.robot.q.copy(), self.time - .002, tuple(self.sequence))
        return GravitySession(self.robot, self.publisher, clock=lambda: self.time)

    def test_repeated_or_mixed_frames_never_count_towards_lock(self):
        session = self.cached_session()
        session.start()
        self.sequence[2] += 1
        for _ in range(3):
            self.time += .01
            self.assertIsNone(session.step())
        self.assertEqual(self.publisher.offer.call_count, 1)
        self.time += .015
        with self.assertRaisesRegex(RuntimeError, '40 ms'):
            session.step()
        self.assertTrue(session.sender.fault.is_set())

    def test_cached_start_cancellation_stale_frame_and_sequence_rollback(self):
        session = self.cached_session()
        with self.assertRaises(InterruptedError):
            session.start(cancelled=lambda: True)
        self.assertFalse(session.attached)
        read = self.robot.read_teaching_feedback
        self.robot.read_teaching_feedback = lambda **kw: (self.robot.q.copy(), self.time - .041, (1,)*6)
        with self.assertRaisesRegex(RuntimeError, '40 ms'):
            session.start()
        self.robot.read_teaching_feedback = read
        session.start()
        self.time += .015
        self.sequence[1] -= 1
        with self.assertRaisesRegex(RuntimeError, '回退'):
            session.step()

    def test_failed_terminal_return_detaches_instead_of_rereading_a_closed_bus(self):
        self.session.start()
        self.robot.arm.is_stopped = True
        self.robot.stop.side_effect = RuntimeError('失能指令失败')
        with self.assertRaisesRegex(RuntimeError, '失能指令失败'):
            self.session.stop()
        self.assertFalse(self.session.attached)
        self.robot.bad = True
        self.session.stop()
        self.robot.stop.assert_called_once()

    def test_thermal_teaching_handoff_uses_last_emitted_packet_and_keeps_j7(self):
        session = self.cached_session()
        session.start()
        arm = self.robot.arm
        arm._send_mit_positions([0.] * 7)
        packet = session.sender.last_sent
        session.sender.publish(dict(position=[.02]*6, torque=[.9]*6, kp=[1.]*6, kd=[1.]*6), self.time)
        arm.shutdown_started = arm.thermal_return_requested = True
        support = arm.thermal_return_factory([.02]*7, [0.]*7, self.time)
        support.send_return([0.]*6 + [.4], lock_timeout=.1, weight=0.)
        for j in range(6):
            arm.motors[j].send_mit.assert_called_with(
                packet[0][j], 0., packet[2][j], packet[3][j], packet[1][j])
        arm.motors[6].send_mit.assert_called_with(.4, 0., 50., 3., 0.)

    def test_rejected_factory_does_not_bypass_position_fallback(self):
        original = self.robot.arm._send_mit_positions
        self.session.start()
        self.session.sender.send([0.] * 7)
        self.session.sender.prepare_return([0.] * 6, Mock(side_effect=AssertionError('stale')))
        self.robot.arm.shutdown_started = True
        self.time += .4
        with self.assertRaisesRegex(ValueError, '过期'):
            self.robot.arm.prepared_return_factory([0.] * 7, [0.] * 7, self.time)
        self.robot.arm._send_mit_positions([0.] * 7, lock_timeout=.1)
        original.assert_called_once_with([0.] * 7, lock_timeout=.1)

    def test_torque_limit_failure_never_attaches(self):
        self.robot.gravity_torque = lambda q: np.full(6, 100.)
        with self.assertRaisesRegex(ValueError, '力矩'): self.session.start()
        self.assertFalse(self.session.attached)

    def test_teaching_ignores_soft_limits_and_height_in_both_directions(self):
        self.robot.q_min[1:3] = np.deg2rad(10.)
        self.robot.tcp_pose_and_jacobian = lambda q, offset: (
            np.array([.9, .9, .1]), None, np.eye(6))
        self.session.start()
        self.time += .05
        self.robot.q[1:3] = np.deg2rad(5.)
        self.session.step()
        self.time += .05
        self.robot.q[1:3] = np.deg2rad(-3.)
        self.session.step()
        for _ in range(18):
            self.time += .05
            self.session.step()
        self.assertEqual(self.publisher.offer.call_args.args[0]['home_ready'], 1)


if __name__ == '__main__': unittest.main()
