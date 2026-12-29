"""Small, time-based velocity ramps for normal tracking only."""
import math

import numpy as np

from robot_follow.control.boundary_home import constrain_joint_velocity


def limit_norm(vector, maximum):
    length = float(np.linalg.norm(vector))
    if not math.isfinite(length):
        raise ValueError('轨迹速度无效')
    return vector * (maximum / length) if length > maximum else vector


class JointTrajectory:
    """Smooth ordinary IK steps, then reapply physical limits to the result.

    A protective hold bypasses this filter. Carry forward only the actual
    constrained command so that it cannot wind up behind a workspace wall.
    """

    def __init__(self, *, response=.025, acceleration=8., acceleration_rise_s=0.):
        self.response = response
        self.acceleration = acceleration
        self.acceleration_rise_s = acceleration_rise_s
        self.previous = np.zeros(6)
        self._last_acceleration = np.zeros(6)
        self._removed = np.zeros(6)

    @property
    def projection_delta(self):
        """Largest absolute joint speed correction by the final limits (rad/s)."""
        return float(np.max(np.abs(self._removed)))

    def reset(self):
        self.previous.fill(0.)
        self._last_acceleration.fill(0.)
        self._removed.fill(0.)

    def update(self, requested, dt, jacobian, limits, joint_cap, cartesian_cap):
        if (not math.isfinite(dt) or dt <= 0. or not np.isfinite(requested).all()
                or not np.isfinite(jacobian).all()):
            raise ValueError('轨迹或雅可比无效')
        dt = min(dt, .025)
        change = (requested - self.previous) * -math.expm1(-dt / self.response)
        # Start with a common scale for coordinated joint motion.
        largest = float(np.max(np.abs(change)))
        step = self.acceleration * dt
        accelerating = self.acceleration_rise_s > 0. and largest > 1e-9 and self.previous @ change >= 0.
        if accelerating:
            # Only carry acceleration along the newest requested change. Limit
            # its rise, never extend the step or slow a braking command.
            direction = change / largest
            along = max(0., float(self._last_acceleration @ direction) / float(direction @ direction))
            rise = self.acceleration * dt / self.acceleration_rise_s
            step = min(step, (along + rise) * dt)
        if largest > step:
            change *= step / largest
        if accelerating and np.any(self._removed):
            # A released joint must not borrow the acceleration of a joint
            # that kept sliding along the boundary.
            resuming = self._removed * change > 0.
            prior = self._last_acceleration[resuming]
            change[resuming] = np.clip(change[resuming],
                                       (np.minimum(prior, 0.) - rise) * dt,
                                       (np.maximum(prior, 0.) + rise) * dt)
        candidate = self.previous + change
        result = constrain_joint_velocity(candidate, jacobian, limits, joint_cap)
        speed = float(np.linalg.norm(jacobian[:3] @ result))
        if speed > cartesian_cap:
            result *= cartesian_cap / speed
        self._removed[:] = candidate - result
        if np.max(np.abs(result)) < .001 and not np.any(requested):
            result.fill(0.)
        if self.acceleration_rise_s:
            # Keep the part of each planned increment that survived projection.
            # A Z correction must neither restart all axes nor seed the next
            # ramp with a forced deceleration.
            self._last_acceleration[:] = np.clip(
                result - self.previous, np.minimum(change, 0.), np.maximum(change, 0.)) / dt
            if not np.any(result):
                self._last_acceleration.fill(0.)
        self.previous[:] = result
        return result
