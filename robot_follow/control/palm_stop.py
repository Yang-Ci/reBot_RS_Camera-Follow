"""Exposure-aligned motion hypotheses for a wrist-mounted camera."""
from collections import deque

import numpy as np


class PalmStopObserver:
    """Compare a fixed palm with constant velocity in the robot base frame.

    Estimate stationary and moving states from a continuous, trusted track.
    The observer provides no velocity commands. Units are metres and seconds.
    """

    # Range measurements are noisier than the bearing at the working distance.
    sigma = np.array([.003, .003, .007])
    steady_sigma = np.array([.007, .007, .015])
    release = np.array([.018, .018, .025])
    trend_window = .40
    sweep_window = .12
    sweep_step = .006

    def __init__(self):
        self.poses = deque(maxlen=32)
        self.samples = deque(maxlen=32)
        self.clear()

    def clear(self, *, poses=False):
        if poses:
            self.poses.clear()
        self.samples.clear()
        self.track = self.sequence = self.anchor = self.departure = None
        self.last_motion = self.last_departure = None
        self.score = None
        self.reset_trend()

    def reset_trend(self, *, keep_samples=False):
        self.moving_xy = False
        self.last_trend = None
        if not keep_samples:
            self.trend_start = None

    def opposes_restart(self, command, stamp, servo_direction):
        return (self.moving_xy and self.last_departure is not None
                and 0. <= stamp - self.last_departure <= self.trend_window
                and (command @ self.last_trend) * servo_direction < 0.)

    def quiet_during_sweep(self, sequence):
        """Check the two image-motion intervals against actual wrist feedback."""
        if self.sequence != sequence or len(self.samples) < 3:
            return False
        start, first = self.samples[-3]
        _, middle = self.samples[-2]
        end, last = self.samples[-1]
        return (end - start <= self.sweep_window
                and np.linalg.norm(last - first) < self.sweep_step
                and np.linalg.norm(middle - first) < self.sweep_step)

    def recent(self, now):
        return bool(self.samples) and 0. <= now - self.samples[-1][0] <= .20

    def record_pose(self, stamp, tcp, rotation, transform):
        """Cache actual camera poses at feedback time, not command time."""
        if self.poses and stamp == self.poses[-1][0]:
            return
        if self.poses and not 0. < stamp - self.poses[-1][0] <= .12:
            self.clear(poses=True)
        origin = tcp + rotation @ transform[:3, 3]
        self.poses.append((stamp, origin, rotation @ transform[:3, :3]))

    def _project(self, point, stamp):
        # Interpolate the same ray transformed by both bracketing poses.
        # No extrapolation from a stale velocity during braking.
        for i in range(len(self.poses) - 1, 0, -1):
            t, origin, rot = self.poses[i]
            before, p, r = self.poses[i - 1]
            if before <= stamp <= t:
                if t - before > .05:
                    return None
                a = (stamp - before) / (t - before)
                world = (1. - a) * (p + r @ point) + a * (origin + rot @ point)
                return world, rot
        return None

    def update(self, point, track, sequence, stamp, moving, *, pose_delay_s=0.):
        if point[2] <= 0 or not np.isfinite(point).all() or not np.isfinite(stamp):
            self.clear()
            return
        if track is not self.track:
            self.clear()
            self.track = track
        if sequence == self.sequence:
            return
        if self.samples and not 0. < stamp - self.samples[-1][0] <= .16:
            self.clear()
            self.track = track
        # A host timestamp marks arrival. Only the pose lookup needs the
        # capture offset. Freshness and sample intervals use the original clock.
        projected = self._project(point, stamp - pose_delay_s)
        if projected is None:
            return  # The next servo tick may supply the upper bracket.
        world, rot = projected
        self.sequence = sequence
        self.samples.append((stamp, world))
        if self.trend_start is None:
            self.trend_start = stamp
        trend = self._lateral_trend(stamp, rot)
        self.moving_xy = bool(trend is not None and self.last_trend is not None
                              and trend @ self.last_trend >= .8)
        self.last_trend = trend
        if self.anchor is not None:
            # Hysteresis about an immutable anchor. A single jump cannot release it.
            delta = world - self.anchor
            # Weight range noise less for the distance test. Compare
            # directions in base coordinates even if the wrist rotated.
            local = delta @ rot
            distance = np.linalg.norm(local / self.release)
            aligned = (self.departure is not None and delta @ self.departure
                       > .90 * np.linalg.norm(delta) * np.linalg.norm(self.departure))
            fast = np.linalg.norm(local[:2]) > .012 and self._fast_restart(rot)
            # A slow restart can accumulate many small steps before crossing
            # the outer tolerance. Require sustained travel away from the anchor.
            drag = self.moving_xy and local[:2] @ trend > .012
            if ((distance > 1. or drag) and aligned) or fast:
                self.anchor = self.departure = None
                self.last_departure = stamp
                if not self.moving_xy:
                    self.samples.clear()
                    self.samples.append((stamp, world))
                self.score = None
            else:
                self.moving_xy = False
                self.departure = delta if distance > .40 else None
            return
        self.score = None
        # A short occlusion may already have taken the servo into hold.
        # Keep testing for a stop before residual filter speed can unlock it.
        if moving:
            self.last_motion = stamp
        if self.last_motion is None or stamp - self.last_motion > .45:
            return
        # A short plateau only counts immediately after a sharp stop.
        # Slowing down into a rounded turn must not qualify.
        window = [(t, x) for t, x in self.samples if stamp - t <= .16]
        start, first = window[0]
        if len(window) >= 3 and stamp - start >= .11:
            prior = next(((t, x) for t, x in self.samples if .04 <= start - t <= .09), None)
            if prior is not None:
                earlier, origin = prior
                if (np.linalg.norm(first - origin) >= .25 * (start - earlier)
                        and self._stationary(window, rot, self.sigma)):
                    return

        # A gradual stop or sustained small corrections may have no distinct
        # braking edge. Require a longer stationary interval for this case.
        window = [(t, x) for t, x in self.samples if stamp - t <= .32]
        if len(window) >= 6 and stamp - window[0][0] >= .25:
            # Camera motion alone can wake the servo. Only latch after a
            # real excursion of the palm in the base frame.
            start, first = window[0]
            if ((self.last_departure is not None and stamp - self.last_departure < .65)
                    or any(np.linalg.norm(first - x) >= .020 for t, x in self.samples
                           if .08 <= start - t <= .45)):
                self._stationary(window, rot, self.steady_sigma, long_window=True)

    def _lateral_trend(self, stamp, rot):
        """Return the direction of a coherent slow drag in the current image plane."""
        window = [(t, x) for t, x in self.samples
                  if t >= self.trend_start and stamp - t <= self.trend_window]
        if len(window) < 8 or stamp - window[0][0] < .24:
            return None
        times, positions = zip(*window)
        xy = (positions - np.mean(positions, axis=0)) @ rot[:, :2]
        dt = times - np.mean(times)
        slope = dt @ xy
        magnitude = np.linalg.norm(slope)
        energy = dt @ dt
        speed = magnitude / energy
        if not .020 <= speed <= .16:
            return None

        # R² along the fitted direction. Allow small deviations once moving,
        # but never release a hold on a single jump or a depth-only change.
        direction = slope / magnitude
        projection = xy @ direction
        # The full window still has a slope just after a stop. Check actual
        # progress over the latest 100 ms before carrying that slope forward.
        start = np.searchsorted(dt, dt[-1] - .10, side='right') - 1
        expected = speed * (dt[-1] - dt[start])
        progress = projection[-1] - projection[start]
        if progress < .20 * expected and expected - progress > 2. * self.sigma[0]:
            return None
        explained = magnitude**2 / energy
        fit = explained / (projection @ projection)
        if self.moving_xy:
            return direction if fit >= .45 and projection[-1] > 0. else None
        if fit < .72 or explained < .60 * np.sum(xy**2):
            return None
        n = len(window) // 3
        if np.mean(projection[-n:]) - np.mean(projection[:n]) < .006:
            return None

        # Compare the line to the best single step between two stationary
        # levels. Noise can make one jump look like several small advances.
        # With centred data each split needs only the prefix sum.
        count = len(window)
        k = np.arange(1, count)
        steps = np.cumsum(projection)[:-1]**2 * count / (k * (count - k))
        # Prefer a hold when the two models explain nearly the same motion.
        if np.max(steps) >= .90 * explained:
            return None
        return direction

    def _fast_restart(self, rot):
        # An early stop estimate can be off-centre while the wrist decelerates.
        # Two fast, aligned steps can cross the anchor on the way out.
        if len(self.samples) < 3:
            return False
        t0, first = self.samples[-3]
        _, middle = self.samples[-2]
        t1, last = self.samples[-1]
        if t1 - t0 > self.sweep_window or np.linalg.norm((last - first) @ rot[:, :2]) < .018:
            return False
        a, b = middle - first, last - middle
        u, v = np.linalg.norm(a), np.linalg.norm(b)
        return min(u, v) >= self.sweep_step and a @ b > .85 * u * v

    def _stationary(self, window, rot, sigma, *, long_window=False):
        times, positions = zip(*window)
        centre = np.mean(positions, axis=0)
        residual = (positions - centre) @ rot / sigma
        dt = times - np.mean(times)
        # Twice the log likelihood gain from fitting a 3-D velocity
        # instead of a constant. Reject noisy clouds even at zero slope.
        slope = dt @ residual
        time_energy = dt @ dt
        self.score = float(slope @ slope / time_energy)
        if self.score >= 4. or np.max(np.linalg.norm(residual, axis=1)) >= 1.8:
            return False
        # A slow drag can fit inside the spatial tolerance. Reject a
        # coherent trend on any axis. With just a few frames require a
        # near-perfect fit, since noise alone can resemble a short line.
        velocity = slope * sigma / time_energy
        min_r2 = .70 if long_window else .97
        linear = slope**2 > min_r2 * time_energy * np.sum(residual**2, axis=0)
        if long_window:
            if np.linalg.norm(velocity) > .04:
                return False
            # A rounded turn can have zero mean velocity at its apex.
            # Fit a quadratic after removing its constant and linear parts.
            curve = dt**2
            curve -= curve.mean() + (curve @ dt / time_energy) * dt
            fit = slope**2 / time_energy + (curve @ residual)**2 / (curve @ curve)
            # Require both a good fit and more than 2 mm of RMS movement.
            if np.any((fit > .60 * np.sum(residual**2, axis=0))
                      & (fit * sigma**2 > len(dt) * .002**2)):
                return False
        if np.any(linear & (abs(velocity) > .01)):
            return False
        self.reset_trend()
        self.anchor = centre
        # A restart needs two new observations after this decision.
        self.samples.clear()
        self.samples.append(window[-1])
        return True
