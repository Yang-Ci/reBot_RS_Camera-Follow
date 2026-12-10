"""Continuity of camera targets across unreliable depth observations."""

from collections import deque

import numpy as np

from robot_follow.perception.depth import PALM_SUPPORTED_MARGIN_M, REACQUISITION_FRAMES


class DepthTargetRecovery:
    # Camera-space metres. Normal, depth-valid tracking bypasses this gate.
    jump_m = .06
    # Re-acquiring a nearby palm may start with a modest position error. This
    # radius is independent of the much smaller deadband for stationary motion.
    recenter_radius_m = .08
    confirmation_frames = 3
    blend_seconds = .20

    stable_radius_m = .02

    def __init__(self, neutral, *, allow_new_position=False):
        self.neutral = neutral
        self.allow_new_position = allow_new_position
        self.motion_samples = deque(maxlen=REACQUISITION_FRAMES)
        self.reset()

    def reset(self):
        self.motion_samples.clear()
        self.reference = None
        self.last_target = None
        self.anchor = None
        self.holding = False
        self.was_frozen = False
        self.candidate = None
        self.candidate_relocated = False
        self.sequence = None
        self.count = 0
        self.release_time = None

    def _continuous_motion(self, target, stamp, sequence):
        samples = self.motion_samples
        if samples:
            prev_stamp, prev_sequence, prev = samples[-1]
            dt = stamp - prev_stamp
            # Count consecutive camera measurements; one teleport or gap starts over.
            if (sequence != prev_sequence + 1 or not 0 < dt <= .10
                    or np.linalg.norm(target - prev) > min(.06, .006 + 1.2 * dt)
                    or abs(target[2] - prev[2]) > .025):
                samples.clear()
        samples.append((stamp, sequence, target.copy()))
        if len(samples) < samples.maxlen:
            return False
        start, _, origin = samples[0]
        displacement = target - origin
        if np.linalg.norm(displacement) < .035:
            return False
        # Compare intermediate measurements with a constant-velocity segment.
        return all(np.linalg.norm(point - origin - displacement * ((t-start)/(stamp-start))) <= .015
                   for t, _, point in list(samples)[1:-1])

    def update(self, target, visible, frozen, sequence, now, *, bridged=False,
               waiting_for_frame=False, measured_at=None):
        """Return the recovery weight. Count only distinct valid camera frames."""
        valid = visible and target is not None
        if valid and (frozen or self.was_frozen) and not self.holding:
            if (self.reference is None or
                    np.linalg.norm(target[:2] - self.reference[:2]) > self.jump_m):
                self.holding = True
                self.motion_samples.clear()
                self.anchor = self.last_target
                self.release_time = None
                self.candidate = None
                self.sequence = None
                self.count = 0

        if valid:
            self.was_frozen = frozen

        if self.holding:
            # The previous frame aged out between detector updates. It cannot
            # release the hold or contribute another vote.
            if waiting_for_frame and sequence == self.sequence:
                return 0.0
            if self.reference is None:
                near_reference = valid and not self.allow_new_position
            else:
                near_reference = valid and np.linalg.norm(target - self.reference) <= self.jump_m
            # A centered palm at the requested distance can also re-arm tracking
            # without asking the arm to catch up across the workspace.
            centered = valid and np.linalg.norm(target - self.neutral) <= self.recenter_radius_m
            relocated = not (near_reference or centered)
            can_relocate = (self.allow_new_position and valid and np.isfinite(target).all() and
                            0 < target[2] <= self.neutral[2] + PALM_SUPPORTED_MARGIN_M)
            if frozen or bridged or not valid or (relocated and not can_relocate):
                self.count = 0
                self.candidate = None
                self.motion_samples.clear()
                self.sequence = sequence
            elif sequence != self.sequence:
                self.sequence = sequence
                radius = self.stable_radius_m if relocated else self.jump_m
                if (self.candidate is None or relocated != self.candidate_relocated
                        or np.linalg.norm(target - self.candidate) > radius):
                    self.candidate = target.copy()
                    self.candidate_relocated = relocated
                    self.count = 0
                self.count += 1
                required = REACQUISITION_FRAMES if relocated else self.confirmation_frames
                moving = False
                if relocated and can_relocate:
                    moving = self._continuous_motion(target, now if measured_at is None else measured_at, sequence)
                else:
                    self.motion_samples.clear()
                if self.count >= required or moving:
                    self.holding = False
                    self.release_time = now
                    if not near_reference:
                        self.anchor = self.neutral
            if self.holding:
                return 0.0

        if self.release_time is None:
            return 1.0
        fraction = min(1.0, (now - self.release_time) / self.blend_seconds)
        if fraction >= 1.0:
            self.release_time = None
        return fraction * fraction * (3.0 - 2.0 * fraction)

    def apply(self, target, weight, trusted, *, measurement=None):
        if weight < 1.0:
            start = self.neutral if self.anchor is None else self.anchor
            target = start + weight * (target - start)
        self.last_target = target.copy()
        if trusted:
            # Compare camera observations in the same space and time domain.
            # The control target can include lead, a hold anchor or a recovery blend.
            self.reference = self.last_target if measurement is None else measurement.copy()
        return target
