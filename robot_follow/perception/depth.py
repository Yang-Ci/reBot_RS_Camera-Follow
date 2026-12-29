"""Stateful depth validation for fresh palm observations."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
import math

import numpy as np


REACQUISITION_FRAMES = 5
REACQUISITION_DEPTH_MARGIN_M = 0.25
PALM_SUPPORTED_MARGIN_M = 0.50
PALM_CLUSTER_SPREAD_M = 0.035


class DepthGate:
    """Reject jumps and validate reacquisition before projecting a 3D target."""

    def __init__(self, *, desired_depth: float, max_jump: float, max_step: float,
                 freeze_seconds: float, depth_filter: Callable[[float], float],
                 reuse_last_depth: bool = False, direct_palm_depth: bool = False,
                 palm_margin: float = PALM_SUPPORTED_MARGIN_M):
        self.desired_depth = desired_depth
        self.direct_palm_depth = direct_palm_depth
        self.palm_margin = palm_margin
        self.max_jump = max_jump
        self.max_step = max_step
        self.freeze_seconds = freeze_seconds
        self.depth_filter = depth_filter
        self.reuse_last_depth = reuse_last_depth
        self.reference = 0.0
        self.reference_time = 0.0
        self.depth_interrupted = False
        self.reacquisition = []
        self.palm_jump_samples = deque(maxlen=3)

    def reset_reference(self):
        """Discard old-stream history after a camera reconnect or long loss."""
        if self.reference > 0.0:
            reset_filter = getattr(self.depth_filter, 'reset', None)
            if reset_filter is not None:
                reset_filter()
        self.reference = 0.0
        self.reference_time = 0.0
        self.depth_interrupted = False
        self.reacquisition.clear()
        self.palm_jump_samples.clear()

    def _reference_expired(self, now):
        return (self.reference > 0.0 and self.depth_interrupted
                and not self.reuse_last_depth
                and now - self.reference_time > self.freeze_seconds)

    def sampling_reference(self, now):
        return 0.0 if self._reference_expired(now) else self.reference

    def update(self, track, depth_m, project, now, *, palm_supported=False):
        """Update track in place; depth is used only for a fresh observation."""
        depth_m = float(depth_m)
        if not math.isfinite(depth_m):
            depth_m = 0.0
        if track is not None:
            # The tracker reuses its dictionary. Only consecutive samples in
            # the current reference window can contribute to a wrist start.
            track['reference_samples'] = 0
            track['depth_raw_m'] = depth_m
            track['depth_status'] = ('追踪丢失' if track['lost'] != 0 else
                                     '深度样本无效' if depth_m <= 0 else '有效')
        if track is None or track['lost'] >= 30:
            self.reset_reference()
            return
        if track['lost'] != 0:
            self.depth_interrupted = True
            self.reacquisition.clear()
            self.palm_jump_samples.clear()
            if self._reference_expired(now):
                self.reset_reference()
            return

        if self._reference_expired(now):
            self.reset_reference()
        distance = abs(depth_m - self.reference)
        jump = depth_m > 0 and self.reference > 0 and distance > self.max_jump
        samples = self.palm_jump_samples
        measured_jump = (jump and palm_supported and not track.get('bridged', False)
                         and depth_m <= self.desired_depth + self.palm_margin)
        direct_jump = self.direct_palm_depth and measured_jump
        if measured_jump and not direct_jump and distance <= 2 * self.max_jump:
            if samples and now <= samples[-1][0]:
                samples.clear()
            samples.append((now, depth_m))
        else:
            samples.clear()
        confirmed = direct_jump
        if direct_jump:
            track['depth_status'] = '掌内多点确认'
        elif jump:
            if (len(samples) == samples.maxlen and now - samples[0][0] <= .12
                    and max(d for _, d in samples) - min(d for _, d in samples) <= PALM_CLUSTER_SPREAD_M):
                depth_m = float(np.median([d for _, d in samples]))
                confirmed = True
                track['depth_status'] = '掌内多帧确认'
            else:
                track['depth_status'] = '深度跳变拒绝'
                depth_m = 0.0

        if self.reference == 0:
            margin = self.palm_margin if palm_supported else REACQUISITION_DEPTH_MARGIN_M
            if depth_m > self.desired_depth + margin:
                track['depth_status'] = '超出初始距离'
                depth_m = 0.0
            if depth_m <= 0.0 or track.get('bridged', False):
                self.reacquisition.clear()
                if depth_m > 0.0:
                    track['depth_status'] = '等待实测深度参考'
                    depth_m = 0.0
            elif not self.direct_palm_depth:
                self.reacquisition.append(depth_m)
                if max(self.reacquisition) - min(self.reacquisition) > self.max_jump:
                    self.reacquisition = [depth_m]
                track['reference_samples'] = len(self.reacquisition)
                if len(self.reacquisition) == REACQUISITION_FRAMES:
                    depth_m = float(np.median(self.reacquisition))
                    self.reacquisition.clear()
                else:
                    track['depth_status'] = '建立深度参考'
                    depth_m = 0.0

        if depth_m > 0:
            # Confirmed measurements can lead the filtered reference during motion.
            # Always bound the projected depth step, including the next filter update.
            if self.reference > 0 and not confirmed:
                depth_m = float(np.clip(depth_m, self.reference - self.max_step,
                                        self.reference + self.max_step))
            depth_m = self.depth_filter(depth_m)
            if self.reference > 0:
                depth_m = float(np.clip(depth_m, self.reference - self.max_step,
                                        self.reference + self.max_step))
            self.reference = depth_m
            self.reference_time = now
            self.depth_interrupted = False
            track['x3d'], track['y3d'], track['z3d'] = project(track['u'], track['v'], depth_m)
            track['z3d_frozen'] = False
            return

        self.depth_interrupted = True
        if self._reference_expired(now):
            self.reset_reference()
        if self.reference > 0.0:
            track['x3d'], track['y3d'], _ = project(track['u'], track['v'], self.reference)
            track['z3d'] = self.reference if self.reuse_last_depth else self.desired_depth
            track['z3d_frozen'] = True
        else:
            track['z3d'] = 0.0
            track['z3d_frozen'] = False
