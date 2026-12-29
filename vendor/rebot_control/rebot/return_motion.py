"""Joint-space parking trajectory. All inputs and outputs are raw motor radians."""
from __future__ import annotations

import math
from dataclasses import dataclass

from .config import GRIPPER_MOTOR_ID, ReturnZeroConfig


def minimum_jerk(progress: float) -> float:
    """Quintic interpolation with zero velocity and acceleration at both ends."""
    s = max(0., min(1., progress))
    return s**3 * (10. + s * (-15. + 6. * s))


@dataclass(frozen=True)
class ReturnPlan:
    start: tuple[float, ...]
    speed_deg_s: float
    gripper_speed_deg_s: float
    handoff_steps: int
    arm_steps: int
    gripper_steps: int

    @classmethod
    def build(cls, start, config: ReturnZeroConfig, hz, *, motor_ids, thermal,
              measured=True, handoff=None):
        if (not len(start) or len(start) != len(motor_ids) or not all(map(math.isfinite, start))
                or not math.isfinite(hz) or hz <= 0.):
            raise ValueError('回零起点或控制频率无效')
        speed = config.max_speed_deg_s
        if thermal:
            speed = min(speed, config.thermal_max_speed_deg_s)

        def steps(distance, limit, minimum):
            # Peak derivative of the quintic is 15/8 at the midpoint.
            duration = max(minimum, 1.875 * math.degrees(distance) / limit)
            return max(2, math.ceil(hz * duration))

        grip_speed = speed
        if not thermal and len(start) == 7 and motor_ids[6] == GRIPPER_MOTOR_ID:
            if measured and config.gripper_max_speed_deg_s is not None:
                grip_speed = config.gripper_max_speed_deg_s
            arm = steps(max(map(abs, start[:6])), speed, config.min_time_s)
            gripper = steps(abs(start[6]), grip_speed, config.min_time_s)
        else:
            arm = gripper = steps(max(map(abs, start)), speed, config.min_time_s)
        transition = 0
        if handoff is not None:
            if len(handoff) != 6 or not all(map(math.isfinite, handoff)):
                raise ValueError('回零交接位置无效')
            distance = max(abs(q - old) for q, old in zip(start[:6], handoff, strict=True))
            transition = steps(distance, speed, .5)
        return cls(tuple(start), speed, grip_speed, transition, arm, gripper)

    @property
    def motion_steps(self):
        return max(self.arm_steps, self.gripper_steps)

    def samples(self):
        """Hold the measured pose while transferring support, then park all motors."""
        if self.handoff_steps:
            for tick in range(self.handoff_steps + 1):
                yield list(self.start), minimum_jerk(tick / self.handoff_steps)
        for tick in range(1, self.motion_steps + 1):
            remaining = 1. - minimum_jerk(tick / self.arm_steps)
            positions = [q * remaining for q in self.start]
            if self.arm_steps != self.gripper_steps:
                positions[6] = self.start[6] * (1. - minimum_jerk(tick / self.gripper_steps))
            yield positions, 1.
