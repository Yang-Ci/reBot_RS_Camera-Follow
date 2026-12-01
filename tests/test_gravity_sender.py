import threading
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np

from robot_follow.control.gravity_sender import GravitySender


class GravitySenderTests(unittest.TestCase):
    def setUp(self):
        self.now = 1.
        self.original = Mock()
        self.arm = SimpleNamespace(_send_mit_positions=self.original, shutdown_started=False,
            target_lock=threading.RLock(), target_positions=[0.]*7, command_positions=[0.]*7,
            motor_count=7, motors=[SimpleNamespace(send_mit=Mock()) for _ in range(7)],
            config=SimpleNamespace(motors=[SimpleNamespace(kp=50., kd=3.) for _ in range(7)]),
            _io_lock_guard=lambda timeout: nullcontext())
        self.sender = GravitySender(self.arm, clock=lambda: self.now)
        self.command = {'position':[.1]*6,'torque':[2.]*6,'kp':[8.]*6,'kd':[1.]*6}

    def test_normal_then_stale_holds_and_flags(self):
        self.sender.publish(self.command, 1.)
        self.sender.attach()
        self.arm._send_mit_positions([0.]*7)
        self.arm.motors[0].send_mit.assert_called_with(.1, 0., 8., 1., 2.)
        self.assertFalse(self.sender.fault.is_set())
        self.now = 1.31
        self.arm._send_mit_positions([0.]*7)
        self.arm.motors[0].send_mit.assert_called_with(.1, 0., 50., 3., 0.)
        self.assertTrue(self.sender.fault.is_set())

    def test_shutdown_uses_original_and_detach_restores(self):
        self.sender.publish(self.command, 1.); self.sender.attach()
        self.arm.shutdown_started = True
        self.arm._send_mit_positions([0.]*7)
        self.original.assert_called_once()
        self.sender.prepare_return([.2]*6, Mock())
        self.sender.finish_return()
        self.assertEqual(self.arm.target_positions[:6], [.1]*6)
        self.assertEqual(self.arm.command_positions[:6], [.1]*6)
        self.assertIs(self.arm._send_mit_positions, self.original)

    def test_return_preserves_support_then_updates_it_from_feedback(self):
        self.sender.publish(self.command, self.now)
        self.sender.attach()
        self.sender.send([.1]*7)
        gravity = Mock(return_value=np.ones(6))
        self.sender.prepare_return([.12]*6, gravity)
        self.arm.shutdown_started = True
        self.arm.thermal_return_requested = self.arm.emergency_disconnect_requested = False
        target = [.12]*6 + [.5]
        self.sender.send(target, lock_timeout=.1)
        self.arm.motors[3].send_mit.assert_called_with(.1, 0., 8., 1., 2.)
        self.now += .25
        self.sender.send(target, lock_timeout=.1)
        self.arm.motors[3].send_mit.assert_called_with(.11, 0., 29., 2., 1.5)
        self.now += .25
        self.sender.send(target, lock_timeout=.1)
        self.arm.motors[3].send_mit.assert_called_with(.12, 0., 50., 3., 1.)
        self.arm.motors[6].send_mit.assert_called_with(.5, 0., 50., 3., 0.)
        gravity.side_effect = ValueError('stale')
        for dt, torque in [(0., 1.), (.25, .5), (.25, 0.)]:
            self.now += dt
            self.sender.send(target, lock_timeout=.1)
            self.arm.motors[3].send_mit.assert_called_with(.12, 0., 50., 3., torque)
        self.arm.thermal_return_requested = True
        self.sender.send(target, lock_timeout=.1)
        self.original.assert_called_once_with(target, lock_timeout=.1)

    def test_bad_command_never_attaches(self):
        self.command['torque'] = [float('nan')]*6
        with self.assertRaises(ValueError): self.sender.publish(self.command, 1.)
        with self.assertRaises(RuntimeError): self.sender.attach()
        self.assertIs(self.arm._send_mit_positions, self.original)


if __name__ == '__main__': unittest.main()
