"""Continuity of camera targets across unreliable depth observations."""

import numpy as np

from robot_follow.perception.depth import PALM_SUPPORTED_MARGIN_M, REACQUISITION_DEPTH_MARGIN_M


class DepthTargetRecovery:
    # Camera-space metres. Normal, depth-valid tracking bypasses this gate.
    jump_m = .06
    # Re-acquiring a nearby palm may start with a modest position error. This
    # radius is independent of the much smaller deadband for stationary motion.
    recenter_radius_m = .08
    confirmation_frames = 3
    blend_seconds = .20

    def __init__(self, neutral, *, allow_new_position=False, require_single_track=False):
        self.require_single_track = require_single_track
        self.neutral = neutral
        self.allow_new_position = allow_new_position
        self.reset()

    def reset(self):
        self.reference = None
        self.last_target = None
        self.anchor = None
        self.holding = False
        self.was_frozen = False
        self.candidate = None
        self.sequence = None
        self.count = 0
        self.vote_time = None
        self.vote_track = None
        self.release_time = None

    def start_release(self, anchor, now, *, first_step_s=0.):
        """Ramp gain without steering back to a previous hand on reacquisition."""
        self.holding = False
        self.anchor = None if anchor is None else anchor.copy()
        self.release_time = now - first_step_s

    def update(self, target, visible, frozen, sequence, now, *, bridged=False,
               waiting_for_frame=False, first_step_s=0., track=None, point=None, stamp=None):
        """Return the recovery weight. Count only distinct valid camera frames."""
        valid = visible and target is not None
        if valid and (frozen or self.was_frozen) and not self.holding:
            if (self.reference is None or
                    np.linalg.norm(target[:2] - self.reference[:2]) > self.jump_m):
                self.holding = True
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
            if self.require_single_track:
                # D435i can lose a palm near a frame edge. Verify a new cluster
                # against independent RGB + depth frames, never repeated servo
                # samples, extrapolated pixels or the previous hand's location.
                raw = np.asarray(point) if point is not None else None
                measured = (valid and not frozen and not bridged and track is not None
                            and raw is not None and raw.shape == (3,) and np.isfinite(raw).all()
                            and 0 < raw[2] <= self.neutral[2] + REACQUISITION_DEPTH_MARGIN_M
                            and stamp is not None and 0 <= now - stamp <= .12)
                if not measured:
                    self.count = 0
                    self.sequence = sequence
                elif sequence != self.sequence:
                    if (not self.count or track is not self.vote_track
                            or not 0 < stamp - self.vote_time <= .10
                            or np.linalg.norm(raw - self.candidate) > self.jump_m):
                        self.candidate = raw.copy()
                        self.count = 0
                    self.sequence = sequence
                    self.vote_time = stamp
                    self.vote_track = track
                    self.count += 1
                    if self.count >= self.confirmation_frames:
                        self.start_release(target, now, first_step_s=first_step_s)
            elif self.allow_new_position:
                # The 305 perception pipeline has already checked this measured depth.
                # Requiring a cluster of stationary positions stalls a moving palm.
                measured = (valid and not frozen and not bridged and np.isfinite(target).all()
                            and 0 < target[2] <= self.neutral[2] + PALM_SUPPORTED_MARGIN_M)
                if measured:
                    # A measured single hand can resume at its actual position
                    # immediately. Other recoveries still blend from the old target.
                    anchor = target if first_step_s > 0. else self.anchor
                    self.start_release(anchor, now, first_step_s=first_step_s)
            elif frozen or bridged or not (near_reference or centered):
                self.count = 0
                self.candidate = None
                self.sequence = sequence
            elif sequence != self.sequence:
                self.sequence = sequence
                if self.candidate is None or np.linalg.norm(target - self.candidate) > self.jump_m:
                    self.candidate = target.copy()
                    self.count = 0
                self.count += 1
                if self.count >= self.confirmation_frames:
                    self.start_release(self.anchor if near_reference else self.neutral, now)
            if self.holding:
                return 0.0

        if self.release_time is None:
            return 1.0
        fraction = min(1.0, (now - self.release_time) / self.blend_seconds)
        if fraction >= 1.0:
            self.release_time = None
        return fraction * fraction * (3.0 - 2.0 * fraction)

    def apply(self, target, weight, trusted):
        if weight < 1.0:
            start = self.neutral if self.anchor is None else self.anchor
            target = start + weight * (target - start)
        self.last_target = target.copy()
        if trusted:
            self.reference = self.last_target
        return target
