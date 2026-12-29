"""Confirm parking from distinct, post-trajectory motor replies."""
from __future__ import annotations

import math


def check_drive(state, motor_id):
    """RobStride MIT status includes drive faults in the arbitration ID."""
    if (state.can_id != motor_id or state.status_code != 2
            or (state.arbitration_id >> 16) & 0x3f or getattr(state, 'fault_code', 0)):
        raise RuntimeError(f'J{motor_id} 反馈编号异常或驱动未正常运行')


class ZeroSettle:
    MAX_AGE = .040
    LOSS_TIMEOUT = .100
    NEAR_ZERO_DEG = 1.5

    def __init__(self, config, start, motor_ids):
        self.cfg = config
        self.ids = tuple(motor_ids)
        self.start = self.last_valid = start
        self.sequence = self.latest_sequence = None
        self.angles = self.speeds = self.mean_speeds = None
        self.reason = '等待新的电机反馈'
        self.stable_since = None
        self.new_frame = self.residual = self.confirmed = False
        self.dt = 0.

    def _reset(self, reason):
        self.stable_since = None
        self.residual = self.confirmed = False
        self.reason = reason
        return False

    def observe(self, samples, now, *, allow_residual=False):
        """A mixed sweep may invalidate a window, but cannot advance it."""
        self.new_frame = False
        if now - self.last_valid > self.LOSS_TIMEOUT:
            raise RuntimeError(f'回零反馈超过 100 ms 未更新，{self.reason}')
        if len(samples) != len(self.ids):
            return self._reset('电机反馈不完整')
        stamps, angles, velocities, sequence = [], [], [], []
        for j, sample in zip(self.ids, samples):
            if sample is None:
                return self._reset(f'J{j} 反馈缺失')
            age, state = sample.feedback_age_s, sample.state
            if not 0. <= age <= self.MAX_AGE or now - age <= self.start:
                return self._reset(f'J{j} 反馈过期')
            check_drive(state, j)
            if not all(math.isfinite(x) for x in (state.pos, state.vel)):
                return self._reset(f'J{j} 位置或速度无效')
            stamps.append(now - age)
            angles.append(math.degrees(state.pos))
            velocities.append(math.degrees(state.vel))
            sequence.append(sample.feedback_sequence)

        stamp = min(stamps)
        if self.latest_sequence is not None and any(a < b for a, b in zip(sequence, self.latest_sequence)):
            raise RuntimeError('回零反馈序号回退')
        self.latest_sequence = sequence
        complete = self.sequence is None or all(a > b for a, b in zip(sequence, self.sequence))
        gap = stamp - self.last_valid
        if gap > self.MAX_AGE:
            self._reset('回零反馈间隔过长')
        if complete and gap > 0.:
            self.dt = min(.01, gap)
            self.last_valid, self.sequence = stamp, sequence
            self.angles, self.speeds = angles, velocities
            self.new_frame = True

        tolerance = self.cfg.zero_tolerance_deg
        limit = max(tolerance, self.NEAR_ZERO_DEG) if allow_residual else tolerance
        worst = max(range(len(angles)), key=lambda i: abs(angles[i]))
        if abs(angles[worst]) > math.nextafter(limit, math.inf):
            return self._reset(f'J{self.ids[worst]} 偏差 {angles[worst]:+.2f}°')
        if self.stable_since is None:
            if not self.new_frame:
                return False
            self.stable_since = max(stamps)
            self.low, self.high = angles.copy(), angles.copy()
            self.velocity_sum = [0.] * len(angles)
            self.frame_count = 0
        for i, q in enumerate(angles):
            self.low[i], self.high[i] = min(self.low[i], q), max(self.high[i], q)
            if self.high[i] - self.low[i] > self.cfg.zero_span_deg:
                return self._reset(f'J{self.ids[i]} 仍在移动')
        self.residual = max(max(self.high), -min(self.low)) > math.nextafter(tolerance, math.inf)
        if not self.new_frame:
            # J7 and the arm can finish on alternating CAN sweeps. Retain a
            # previously verified window only while its last full frame is fresh.
            return self.confirmed and now - self.last_valid <= self.MAX_AGE
        # Signed means reject sustained motion. The independent span test
        # prevents oscillation around zero from cancelling in the average.
        self.frame_count += 1
        for i, speed in enumerate(velocities):
            self.velocity_sum[i] += speed
        if stamp - self.stable_since < self.cfg.settle_time_s:
            self.reason = '连续稳定时间不足'
            return False
        self.mean_speeds = [v / self.frame_count for v in self.velocity_sum]
        fastest = max(range(len(angles)), key=lambda i: abs(self.mean_speeds[i]))
        if abs(self.mean_speeds[fastest]) > self.cfg.zero_speed_deg_s:
            return self._reset(f'J{self.ids[fastest]} 平均速度 {self.mean_speeds[fastest]:+.2f}°/s')
        self.confirmed = True
        return True
