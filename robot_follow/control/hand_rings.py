"""Screen-style angular start/stop hysteresis for a measured hand."""
from __future__ import annotations

import math

import numpy as np


START_DEG = 3.
STOP_DEG = START_DEG / 4.
CONFIRM_S = .25
FAST_START_DEG = 5.
FAST_CONFIRM_S = .065
MAX_GAP_S = .12
MAX_BEARING_STEP = math.radians(9.)
CHASE_RECOVERY_S = .018
ORIENTATION_BLEND_RAD = math.radians(.5)
WEBCAM_HORIZONTAL_FOV_DEG = 60.  # Same nominal field of view as the screen simulator.


def webcam_focal_px(width):
    return .5 * width / math.tan(math.radians(WEBCAM_HORIZONTAL_FOV_DEG / 2))


def _blend(value, low, high):
    t = max(0., min(1., (value - low) / (high - low)))
    return t * t * (3. - 2. * t)


def _bearing(tangent):
    length = float(np.linalg.norm(tangent))
    angle = math.atan(length)
    return tangent * (angle / max(length, 1e-12)), angle


def smooth_chase(previous, requested, dt):
    """Apply reductions immediately. Ease back up after a fresh capture."""
    if requested <= previous:
        return requested
    return previous + (requested - previous) * -math.expm1(-dt / CHASE_RECOVERY_S)


def wrist_orientation_weight(angle, deadband):
    """Ease wrist correction in by angle, without delaying translation."""
    if deadband <= 0.:
        return 1.
    return _blend(angle, deadband, deadband + ORIENTATION_BLEND_RAD)


class HandRings:
    """Filter the angular error once per capture, never once per servo tick.

    The caller supplies the image-plane tangent (x/z, y/z) of the desired
    correction. A stopped target between the two circles stays stopped.
    """
    outer = math.radians(START_DEG)
    inner = math.radians(STOP_DEG)
    fast_start = math.radians(FAST_START_DEG)

    def __init__(self):
        self.reset()

    def reset(self):
        self.track = self.stamp = self.sequence = None
        self.previous = self.error = None
        self.offset = self.edge = self.outward_rate = 0.
        self._rate = self._direction = None
        self._latched = self._missing = False
        self._cancel_pending()

    def _cancel_pending(self):
        self.pending = self.last_outside = None
        self.frames = 0
        self._clear_fast()

    def _clear_fast(self):
        self.fast_since = self.fast_direction = None
        self.fast_frames = 0

    @property
    def tracking(self):
        return self._latched and not self._missing

    def miss(self, now):
        """Hold immediately. Only an established track may bridge a brief miss."""
        if not self._latched or not 0 <= now - self.stamp <= MAX_GAP_S:
            self.reset()
        else:
            self._missing = True
            self._rate = self._direction = None
            self.offset = self.edge = self.outward_rate = 0.

    @property
    def mode(self):
        if self.tracking:
            return 'tracking'
        if self.pending is not None:
            return 'confirming'
        return 'standby'

    def _fast_confirmed(self, raw, magnitude, stamp):
        # Require three separate, aligned observations well clear of the
        # activation ring. A near-threshold wobble still uses the slow gate.
        if magnitude < self.fast_start:
            self._clear_fast()
            return False
        direction = raw / magnitude
        if self.fast_since is None or direction @ self.fast_direction < .85:
            self.fast_since = stamp
            self.fast_direction = direction
            self.fast_frames = 0
        self.fast_frames += 1
        return self.fast_frames >= 3 and stamp - self.fast_since >= FAST_CONFIRM_S

    def _prime_fast_start(self, window, raw):
        """Count two earlier bearings, never their velocity or position error."""
        if (len(window) != 3 or window[-1][0] is not self.track or window[-1][1] != self.stamp
                or not 0. < self.stamp - window[0][1] <= MAX_GAP_S):
            return
        previous = []
        next_stamp = self.stamp
        for track, stamp, point in reversed(window[:-1]):
            if (track is not self.track or not stamp < next_stamp or len(point) != 3
                    or not np.isfinite(point).all() or point[2] <= 0.):
                return
            bearing, angle = _bearing(np.asarray(point[:2]) / point[2])
            if angle < self.fast_start or np.linalg.norm(bearing - raw) > MAX_BEARING_STEP:
                return
            previous.append((bearing, angle, stamp))
            raw, next_stamp = bearing, stamp
        for sample in reversed(previous):
            self._fast_confirmed(*sample)

    def _motion(self, raw, dt):
        # Use the newest direction, limited by evidence from both intervals.
        # A turn cancels the extra lead, never the position controller.
        self.outward_rate = 0.
        self._direction = None
        if self.previous is None or self._missing or not .010 <= dt <= .085:
            self._rate = None
            return
        rate = (raw - self.previous) / dt
        if self._rate is not None:
            a, b = float(np.linalg.norm(self._rate)), float(np.linalg.norm(rate))
            if (.12 < min(a, b) and max(a, b) < min(3., 3. * min(a, b))
                    and rate @ self._rate > .75 * a * b):
                along = min(float(rate @ raw), float(self._rate @ raw))
                if along > 0.:
                    self.outward_rate = (along / float(np.linalg.norm(raw))
                                         * _blend(min(a, b), .12, .40))
                    self._direction = rate / b
        self._rate = rate

    def update(self, tangent, track, sequence, stamp, *, frame_xy=None, depth_window=()):
        tangent = np.asarray(tangent, dtype=float)
        if (track is None or tangent.shape != (2,) or not np.isfinite(tangent).all()
                or not math.isfinite(stamp)):
            self.reset()
            return
        if self.track is not track:
            self.reset()
        elif self.sequence == sequence:
            return
        elif sequence < self.sequence or stamp <= self.stamp:
            self.reset()
            return
        elif stamp - self.stamp > MAX_GAP_S:
            self.reset()
        elif sequence != self.sequence + 1:
            self._clear_fast()
            self._rate = None

        raw, raw_angle = _bearing(tangent)
        if self.previous is not None and np.linalg.norm(raw - self.previous) > MAX_BEARING_STEP:
            self.reset()
        dt = stamp - self.stamp if self.stamp is not None else 0.
        self._motion(raw, dt)
        if self.error is None or self._missing:
            # A brief miss can preserve the latch, not the old bearing.
            self.error = raw.copy()
        else:
            # During a sweep, accept more of the latest observation even if
            # it is already coming back towards the centre. No assumed path.
            previous_angle = float(np.linalg.norm(self.error))
            far = _blend(max(raw_angle, previous_angle), self.outer, math.radians(9.))
            moving = (_blend(float(np.linalg.norm(self._rate)), .20, .90)
                      if self.tracking and self._rate is not None else 0.)
            tau = .090 - .062 * max(far, moving)
            if self.tracking and raw @ self.error <= 0.:
                # Crossing between exposures must not steer to the old side.
                # Actual changes of joint velocity still go through the ramp.
                self.error = raw.copy()
            else:
                self.error += (raw - self.error) * -math.expm1(-dt / tau)
        self._missing = False
        self.track, self.sequence, self.stamp, self.previous = track, sequence, stamp, raw
        angle = float(np.linalg.norm(self.error))
        self.offset = min(raw_angle, angle)
        self.edge = 0.
        if frame_xy is not None:
            # Distance to the nearest image edge in the actual wrist frame.
            # The smaller vertical FOV needs priority sooner than horizontal.
            x, y = (abs(2. * v - 1.) for v in frame_xy)
            response = _blend(self.offset, self.outer, math.radians(9.))
            self.edge = response * max(_blend(x, .4, .8), _blend(y, .25, .65))
        if raw_angle <= self.inner:
            # A real hand reaching the centre should not be chased for another
            # filter time constant. Brake through the normal joint trajectory.
            self.error = raw.copy()
            self._latched = False
            self._cancel_pending()
            return
        if self.tracking:
            if angle <= self.inner:
                self._latched = False
            return

        # Small excursions across the outer guide can interrupt a confirmation
        # briefly, but an inward or opposite observation cannot start a move.
        if self.last_outside is not None and stamp - self.last_outside > MAX_GAP_S:
            self._cancel_pending()
        if raw @ self.error < 0.:
            self._cancel_pending()
        elif angle >= self.outer and raw_angle >= self.outer:
            if self.pending is None:
                self.pending = stamp
                if depth_window and raw_angle >= self.fast_start:
                    self._prime_fast_start(depth_window, raw)
            self.last_outside = stamp
            self.frames += 1
            fast = self._fast_confirmed(raw, raw_angle, stamp)
            if fast or (self.frames >= 3 and stamp - self.pending >= CONFIRM_S):
                self._latched = True
                self._cancel_pending()
        else:
            self._clear_fast()
            if min(angle, raw_angle) < self.outer - math.radians(.5):
                self._cancel_pending()

    def correction(self):
        """Filtered tangent while tracking, zero during confirmation or hold."""
        if not self.tracking:
            return np.zeros(2)
        angle = float(np.linalg.norm(self.error))
        return self.error * (math.tan(angle) / max(angle, 1e-12))

    def wrist_error(self, depth, desired, deadband, now, *, chase):
        """Translation error in metres, using only a current measured bearing."""
        error = np.zeros(3)
        if not self.tracking or not 0. <= now - self.stamp <= MAX_GAP_S:
            return error
        error[:2] = self.correction() * depth
        distance = float(np.linalg.norm(error[:2]))
        if (self._direction is not None and self._direction @ self.error > 0.
                and self.previous @ self.error > 0.):
            # One short, bounded correction along the measured movement.
            # Never integrate it repeatedly or add motion along Z.
            fresh = 1. - _blend(now - self.stamp, .065, MAX_GAP_S)
            advance = min(.03, .25 * distance, .050 * depth * self.outward_rate)
            error[:2] += self._direction * (fresh * chase * advance)
        dz = depth - desired
        # Moving closer narrows the observable area. Keep the ability to back
        # away from a close hand while prioritising XY near the frame edge.
        scale = 1. - self.edge * (1. if dz > 0. else .5)
        error[2] = math.copysign(max(0., abs(dz) - deadband) * scale, dz)
        return error

    @staticmethod
    def high_speed_weight(speed_limit):
        return _blend(speed_limit, .40, .70)

    def chase_weight(self, speed_limit, feedback, now):
        """Reserve the faster ramp for fresh observations and responsive joints."""
        if not self.tracking or feedback is None:
            return 0.
        lag = float(np.max(np.abs(np.subtract(feedback['actual'], feedback['command']))))
        feedback_age = now - feedback['time'] + feedback.get('read_ms', 0.) / 1000.
        # The 70 cm/s preset reaches full response at 7 degrees. Require
        # both the newest and filtered bearings to support that offset.
        full_angle = math.radians(9. - 2. * self.high_speed_weight(speed_limit))
        response = _blend(self.offset, self.outer, full_angle)
        return (response * _blend(speed_limit, .10, .30)
                * (1. - _blend(lag, .11, .17))
                * (1. - _blend(feedback_age, .06, .12))
                * (1. - _blend(now - self.stamp, .085, MAX_GAP_S)))
