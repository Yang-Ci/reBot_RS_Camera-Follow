"""Bounded, freshness-checked MIT command bridge for the existing SDK sender."""
from __future__ import annotations

from functools import partial
import threading
import time
import numpy as np


def gravity_model_parameters(robot):
    limits = np.array([robot.model.effortLimit[
        robot.model.joints[robot.model.getJointId(name)].idx_v]
        for name in robot.joint_names], dtype=float) * .5
    if limits.shape != (6,) or not np.isfinite(limits).all() or np.any(limits <= 0.):
        raise ValueError('重力补偿力矩限制无效')
    scale = np.array([1., .98, .98, 1., 1., 1.])
    return lambda value: robot.gravity_torque(value) * scale, limits


def gravity_from_feedback(robot, measured, sampled, gravity, limits, clock=time.monotonic):
    def read_torque():
        try:
            actual, _ = robot.read_recent_joint_positions()
        except (RuntimeError, AttributeError):
            # A direct read can briefly age out earlier axes' cached replies.
            if clock() - sampled > .10:
                raise
            actual = measured
        torque = gravity(actual)
        if (torque.shape != (6,) or not np.all(np.isfinite(torque))
                or np.any(np.abs(torque) > limits)):
            raise ValueError('回零重力补偿力矩无效或超出限制')
        return torque
    return read_torque


class GravitySender:
    """Replace only the SDK's command sender while teaching is active.

    The SDK retains its single CAN sender and temperature/shutdown workers.
    A stale sample holds the last target using normal position gains and marks
    a fault; it does not falsely report that the physical arm is safe.
    """
    def __init__(self, arm, max_age=.30, clock=time.monotonic):
        self.arm, self.max_age, self.clock = arm, max_age, clock
        self.original = arm._send_mit_positions
        self.lock = threading.Lock()
        self.snapshot = None
        self.last_sent = None
        self.return_gravity = None
        self.return_started = None
        self.return_fallback = None
        self.return_warning = ''
        self.fault = threading.Event()
        self.attached = False
        self.thermal_factory = None

    def publish(self, command, sampled_at):
        vectors = []
        for key in ('position', 'torque', 'kp', 'kd'):
            value = np.asarray(command[key], dtype=float)
            if value.shape != (6,) or not np.isfinite(value).all():
                raise ValueError('重力示教指令无效')
            vectors.append(value.copy())
        if not np.isfinite(sampled_at) or sampled_at > self.clock():
            raise ValueError('关节反馈时间无效')
        with self.lock:
            if self.arm.shutdown_started:
                raise RuntimeError('控制器正在停止')
            self.snapshot = (float(sampled_at), *vectors)
            # Keep the SDK fallback aligned with the most recent teaching
            # target if its shutdown worker cannot read the encoders.
            with self.arm.target_lock:
                self.arm.target_positions[:6] = vectors[0].tolist()
                self.arm.command_positions[:6] = vectors[0].tolist()

    def attach(self, robot=None):
        with self.lock:
            if self.attached or self.snapshot is None or self.arm.shutdown_started:
                raise RuntimeError('重力示教发送器状态无效')
            if robot is not None:
                self.previous_factory = getattr(self.arm, 'thermal_return_factory', None)
                self.thermal_factory = partial(self.prepare_supported_return, robot=robot)
                self.arm.thermal_return_factory = self.thermal_factory
            self.attached = True
            self.arm._send_mit_positions = self.send

    def prepare_return(self, hold_position, gravity_from_feedback):
        # Reset SDK's stale position-ramp state before handing control back.
        hold = np.asarray(hold_position, dtype=float)
        if hold.shape != (6,) or not np.isfinite(hold).all():
            raise ValueError('无法安全交接无效的关节位置')
        with self.lock:
            if self.arm.shutdown_started:
                return
            with self.arm.target_lock:
                self.arm.target_positions[:6] = hold.tolist()
                self.arm.command_positions[:6] = hold.tolist()
            if (self.last_sent is not None and not self.fault.is_set()
                    and self.clock() - self.snapshot[0] <= self.max_age):
                self.return_gravity = gravity_from_feedback
                self.handoff = self.last_sent
                if self.thermal_factory is not None:
                    self.arm.prepared_return_factory = self.thermal_factory
            else:
                self._detach_locked()

    @property
    def handoff_position(self):
        return self.handoff[0]

    def prepare_supported_return(self, previous, measured, sampled, robot):
        """Called by the shutdown worker only after the MIT sender has stopped."""
        if any(n != 7 for n in (self.arm.motor_count, len(self.arm.motors),
                                len(self.arm.config.motors), len(previous), len(measured))):
            raise ValueError('回零交接的电机数量与负载模型不匹配')
        gravity, limits = gravity_model_parameters(robot)
        actual = np.array(measured[:6])
        if self.attached:
            # A thermal stop can pre-empt teaching before prepare_return().
            # The last packet, not the most recently published target, supplied support.
            if (self.fault.is_set() or self.last_sent is None
                    or not 0. <= self.clock() - self.snapshot[0] <= self.max_age):
                raise ValueError('示教指令已过期或无效')
            hold, torque, kp, kd = self.last_sent
        else:
            motors = self.arm.config.motors[:6]
            kp = np.array([m.kp for m in motors])
            kd = np.array([m.kd for m in motors])
            hold = np.array(previous[:6])
            torque = np.zeros(6)
        if (any(v.shape != (6,) or not np.isfinite(v).all()
                for v in (hold, actual, torque, kp, kd))
                or np.any(np.abs(torque) > limits)
                or np.any(np.abs(kp * (hold - actual)) > limits)):
            raise ValueError('位置保持指令与实测姿态的偏差超出补偿范围')
        self.handoff = self.last_sent = (hold, torque, kp, kd)
        self.return_gravity = gravity_from_feedback(robot, actual, sampled, gravity, limits, self.clock)
        return self

    def send_return(self, positions_rad, *, lock_timeout, weight=None):
        packet = self._return_command(positions_rad, self.clock(), weight)
        self._send_packet(positions_rad, lock_timeout, *packet)
        return [*packet[0], positions_rad[6]]

    def zero_holder(self):
        """Keep the final validated MIT gains and support through verification."""
        _, base, kp, kd = self.last_sent
        zero = np.zeros(7)
        trim = np.zeros(6)
        # Never command past motor zero or increase the model torque. Only
        # unload a small fraction of static support on the load-bearing axes.
        cap = np.minimum(.25 * np.abs(base), kp * np.deg2rad(.55))

        def hold(check, locked, timeout, *, gripper=0.):
            zero[6] = gripper
            if self.return_fallback is not None:
                self.send_return(zero, lock_timeout=timeout, weight=1.)
                return
            if (not locked and check.new_frame and check.last_valid - check.start >= .10
                    and max(map(abs, check.angles)) <= check.NEAR_ZERO_DEG):
                for i in (1, 2, 3):
                    if abs(check.speeds[i]) > check.cfg.zero_speed_deg_s:
                        continue
                    error = np.sign(base[i]) * check.angles[i]
                    step = kp[i] * np.deg2rad(.35) * check.dt
                    if error > check.cfg.zero_tolerance_deg:
                        trim[i] = min(cap[i], trim[i] + step)
                    elif error < 0.:
                        trim[i] = max(0., trim[i] - step)
            self._send_packet(zero, timeout, zero[:6], base - np.sign(base) * trim, kp, kd)
        return hold

    def _detach_locked(self):
        self.attached = False
        self.arm._send_mit_positions = self.original
        if self.thermal_factory is not None:
            self.arm.prepared_return_factory = None
            self.arm.thermal_return_factory = self.previous_factory
            self.thermal_factory = None

    def finish_return(self):
        with self.lock:
            self._detach_locked()

    def _return_command(self, positions_rad, now, weight):
        position, torque, kp, kd = self.handoff
        if self.return_started is None:
            self.return_started = now
        if weight is None:
            # Legacy teaching returns only supply position samples.
            s = min((now - self.return_started) / .5, 1.)
            weight = s**3 * (10. + s * (-15. + 6. * s))
        motors = self.arm.config.motors[:6]
        if self.return_fallback is None:
            try:
                desired_torque = self.return_gravity()
            except Exception as exc:
                # Keep the SDK's position return available on loss of model
                # or feedback. Fade the last *sent* torque only once.
                self.return_fallback = (now, self.last_sent[1])
                self.return_warning = str(exc)
        if self.return_fallback is None:
            output_torque = torque + weight * (desired_torque - torque)
        else:
            failed_at, previous = self.return_fallback
            output_torque = previous * max(0., 1. - (now - failed_at) / .5)
        return (position + weight * (np.asarray(positions_rad[:6]) - position),
                output_torque, kp + weight * (np.array([m.kp for m in motors]) - kp),
                kd + weight * (np.array([m.kd for m in motors]) - kd))

    def send(self, positions_rad, *, lock_timeout=None):
        with self.lock:
            if not self.attached:
                # An SDK iteration might have obtained this bound method before
                # detach; do not emit the pre-handoff ramp target afterward.
                with self.arm.target_lock:
                    positions_rad = self.arm.command_positions.copy()
                return self.original(positions_rad, lock_timeout=lock_timeout)
            if self.arm.shutdown_started:
                # Keep support on an in-flight teaching tick. The shutdown
                # worker calls send_return directly when its handoff succeeds.
                thermal = getattr(self.arm, 'thermal_return_requested', False)
                # With a factory, a shutdown tick reaching the generic sender
                # means handoff validation failed. Never revive a rejected packet.
                if getattr(self.arm, 'emergency_disconnect_requested', False):
                    return
                if lock_timeout is not None and (self.thermal_factory is not None or thermal):
                    return self.original(positions_rad, lock_timeout=lock_timeout)
                if self.return_gravity is None and not thermal:
                    return self.original(positions_rad, lock_timeout=lock_timeout)
                elif lock_timeout is not None:
                    return self.send_return(positions_rad, lock_timeout=lock_timeout)
            if self.return_gravity is not None:
                if self.fault.is_set() or self.clock() - self.snapshot[0] > self.max_age:
                    self.fault.set()
                    self._detach_locked()
                    with self.arm.target_lock:
                        hold = self.arm.command_positions.copy()
                    return self.original(hold, lock_timeout=lock_timeout)
                else:
                    position, torque, kp, kd = self.handoff
            else:
                sampled_at, position, torque, kp, kd = self.snapshot
                if self.fault.is_set() or self.clock() - sampled_at > self.max_age:
                    self.fault.set()
                    torque = np.zeros(6)
                    kp = np.asarray([m.kp for m in self.arm.config.motors[:6]], dtype=float)
                    kd = np.asarray([m.kd for m in self.arm.config.motors[:6]], dtype=float)
            self._send_packet(positions_rad, lock_timeout, position, torque, kp, kd)

    def _send_packet(self, positions_rad, lock_timeout, position, torque, kp, kd):
        if (self.arm.motor_count != 7 or len(positions_rad) != 7
                or len(self.arm.motors) != 7 or len(self.arm.config.motors) != 7):
            raise RuntimeError('机械臂电机数量不匹配')
        with self.arm._io_lock_guard(lock_timeout):
            for index, motor in enumerate(self.arm.motors):
                config = self.arm.config.motors[index]
                if index < 6:
                    motor.send_mit(float(position[index]), 0.0, float(kp[index]),
                                   float(kd[index]), float(torque[index]))
                else:
                    motor.send_mit(float(positions_rad[index]), 0.0,
                                   float(config.kp), float(config.kd), 0.0)
        self.last_sent = (position, torque, kp, kd)
