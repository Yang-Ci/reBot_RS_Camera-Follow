"""Gravity teaching lifecycle using the existing single-owner CAN controller."""
from __future__ import annotations

import threading
import time
from collections import deque
import numpy as np

from robot_follow.control.gravity_sender import GravitySender, gravity_model_parameters, gravity_from_feedback
from robot_follow.control.gravity_teaching import GravityTeachingPolicy


class GravitySession:
    """Sample actual joints and submit bounded gravity-drag commands.

    Construction does not connect hardware. The supplied robot must already be
    initialized and holding its current pose with the existing SDK controller.
    """
    def __init__(self, robot, publisher=None, *, clock=time.monotonic):
        self.robot, self.publisher, self.clock = robot, publisher, clock
        self.stop_event = threading.Event()
        self.sender = GravitySender(robot.io.arm, clock=clock)
        self.cached = hasattr(robot, 'read_teaching_feedback')
        self.sequences = None
        self.policy = None
        self.last_actual = None
        self.last_sample = self.last_read = None
        self.error = ''
        self.last_rate = 0.
        self.recent = deque(maxlen=100)
        self.attached = False

    def _read(self, *, step=False, startup=False, cancelled=None):
        if self.cached:
            q, sampled, sequences = self.robot.read_teaching_feedback(
                startup=startup, cancelled=cancelled)
            finished = self.clock()
            q = np.asarray(q, dtype=float)
            if (q.shape != (6,) or not np.isfinite(q).all() or len(sequences) != 6
                    or not 0. <= finished - sampled <= .040):
                raise RuntimeError('六轴示教反馈无效或超过 40 ms')
            if self.sequences is not None and step:
                # Keep the control-loop deadline independent of SDK packet age.
                gap = finished - self.last_read
                if not 0 < gap <= self.policy.max_sample_s:
                    raise RuntimeError(f'关节反馈超时或时间无效，控制间隔 {gap*1000:.1f} ms')
                # A poll can straddle two MIT cycles. Never differentiate a
                # mixed/repeated frame, refresh its watchdog, or count it as still.
                if any(new < old for new, old in zip(sequences, self.sequences)):
                    raise RuntimeError('示教反馈序号回退')
                if (any(new == old for new, old in zip(sequences, self.sequences))
                        or sampled - self.last_sample < .001):
                    if finished - self.last_sample > .040:
                        raise RuntimeError('六轴示教反馈超过 40 ms 未更新')
                    return None
            self.sequences, self.last_read = sequences, finished
            return q, sampled, finished

        started = self.clock()
        q, _ = self.robot.get_paced_feedback(self.stop_event)
        finished = self.clock()
        q = np.asarray(q, dtype=float)
        if (q.shape != (6,) or not np.isfinite(q).all()
                or finished < started or finished - started > .10):
            raise RuntimeError('实际关节反馈无效或读取超时')
        return q, started, finished

    def start(self, *, cancelled=None):
        arm = self.robot.io.arm
        if (self.robot.is_stopping() or arm.motor_count != 7
                or len(arm.motors) != 7 or len(arm.config.motors) != 7):
            raise RuntimeError('控制器正在停止或电机数量不匹配')
        # The model and configured vendor scale are nominal. Limit commands to
        # half the URDF effort limits until hardware commissioning.
        gravity, limits = gravity_model_parameters(self.robot)
        kp = np.array([motor.kp for motor in arm.config.motors[:6]], dtype=float)
        kd = np.array([motor.kd for motor in arm.config.motors[:6]], dtype=float)
        def jacobian(value):
            _, _, matrix = self.robot.tcp_pose_and_jacobian(value, np.zeros(3))
            return matrix
        self.policy = GravityTeachingPolicy(
            gravity, jacobian,
            limits, hold_kp=kp, hold_kd=kd)
        q, sampled, finished = self._read(startup=True, cancelled=cancelled)
        command = self.policy.update(q, sampled if self.cached else finished)
        if self.robot.is_stopping() or (cancelled and cancelled()):
            raise InterruptedError('示教启动已取消')
        if self.cached and not 0 <= self.clock() - sampled <= .040:
            raise RuntimeError('示教首帧在接管前已过期')
        self.sender.publish(command, sampled)
        self.sender.attach(self.robot)
        self.attached = True
        self.last_actual, self.last_sample = q.copy(), sampled
        self._publish(q, sampled, command, 10.)

    def _publish(self, q, sampled, command, rate):
        self.recent.append((sampled, q.copy()))
        while self.recent and sampled - self.recent[0][0] > .8:
            self.recent.popleft()
        stable = (command['state'] == 'LOCKED' and len(self.recent) >= 5
                  and sampled - self.recent[0][0] >= .4
                  and np.max(np.ptp(np.array([item[1] for item in self.recent]), axis=0)) <= np.deg2rad(.3))
        if self.publisher is None:
            return
        age = max(0., self.clock() - sampled)
        row = {'host_time': self.clock(), 'phase': 'gravity', 'q_cmd_valid': 1,
               'fb_valid': 1, 'fb_age_ms': age * 1000., 'fb_rate_hz': rate,
               'following': 0, 'visible': 0, 'hold_latch': int(command['state'] == 'LOCKED'),
               'servo_failed': 0, 'gravity_state': command['state'], 'home_ready': int(stable)}
        for index in range(6):
            row[f'q_act_{index+1}'] = float(q[index])
            row[f'q_cmd_{index+1}'] = float(command['position'][index])
        self.publisher.offer(row)

    def step(self):
        if not self.attached or self.error:
            raise RuntimeError('重力示教未运行或已故障')
        try:
            if self.robot.is_stopping():
                raise RuntimeError('机械臂控制器正在停止')
            if self.sender.fault.is_set():
                raise RuntimeError('关节反馈过期，已请求位置保持')
            sample = self._read(step=True)
            if sample is None:
                return None
            q, sampled, finished = sample
            command = self.policy.update(q, sampled if self.cached else finished)
            self.sender.publish(command, sampled)
            self.last_rate = 1. / max(sampled - self.last_sample, .001)
            self.last_actual, self.last_sample = q.copy(), sampled
            self._publish(q, sampled, command, self.last_rate)
            return command['state']
        except Exception as exc:
            self.error = str(exc)
            self.sender.fault.set()
            self.publish_fault()
            raise

    def publish_fault(self):
        if self.publisher is not None and self.error:
            self.publisher.offer({'host_time': self.clock(), 'phase': 'gravity',
                'fb_valid': 0, 'q_cmd_valid': 0, 'following': 0, 'visible': 0,
                'hold_latch': 0, 'servo_failed': 1,
                'error': '示教反馈或控制异常，请支撑机械臂并检查急停：' + self.error})

    def stop(self):
        """Handoff from current measured pose and use the SDK return sequence."""
        if not self.attached:
            return
        q, sampled, _ = self._read(startup=True)

        return_gravity = gravity_from_feedback(
            self.robot, q, sampled, self.policy.gravity, self.policy.torque_limit, self.clock)
        self.sender.prepare_return(q, return_gravity)
        try:
            self.robot.stop()
        except BaseException:
            if not self.robot.io.arm.is_stopped:
                raise
            self.sender.finish_return()
            self.attached = False
            raise
        self.sender.finish_return()
        self.attached = False
