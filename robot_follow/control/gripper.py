"""Map measured pinch distances to a filtered, gated gripper target."""
from __future__ import annotations

from collections import deque
from collections.abc import Callable
import math
from statistics import median

import numpy as np


def palm_pinch_ratio(landmarks, world):
    """Measure aperture relative to palm length from one detected hand."""
    if world is None or landmarks is None or len(world) != 21 or len(landmarks) != 21:
        return None
    for i in (0, 4, 8, 9):
        if not (0 <= landmarks[i].x < 1 and 0 <= landmarks[i].y < 1):
            return None
    wrist, thumb, index, middle_mcp = [(world[i].x, world[i].y, world[i].z) for i in (0, 4, 8, 9)]
    palm = math.dist(wrist, middle_mcp)
    tips = math.dist(thumb, index)
    if not (0.025 <= palm <= 0.16 and math.isfinite(tips)):
        return None
    return tips / palm


class GripperMapper:
    """Keep smoothing and deadband state separate from hardware I/O."""

    def __init__(self, *, closed_px: float, open_px: float, closed_deg: float,
                 open_deg: float, initial_deg: float, filter_mode: str,
                 smoothing: float, deadband: float, hold_while_moving: bool,
                 euro_filter: Callable[[float], float], palm_ratio_range=None):
        self.closed_px = closed_px
        self.open_px = open_px
        self.closed_deg = closed_deg
        self.open_deg = open_deg
        self.smoothed = initial_deg
        self.last_sent = initial_deg
        self.filter_mode = filter_mode
        self.smoothing = smoothing
        self.deadband = deadband
        self.hold_while_moving = hold_while_moving
        self.euro_filter = euro_filter
        self.pinch_px = None
        self.palm_ratio_range = palm_ratio_range
        self.pinch_ratio = None
        self.ratios = deque(maxlen=3)
        self.frozen = False
        if filter_mode == 'one_euro':
            self.euro_filter(initial_deg)

    def update_target(self, pinch_px: float) -> None:
        self.pinch_px = pinch_px
        fraction = float(np.interp(pinch_px, [self.closed_px, self.open_px], [0., 1.]))
        self._update_fraction(fraction)

    def clear_observation(self):
        self.ratios.clear()
        self.pinch_ratio = None
        self.pinch_px = None

    def update_from_hand(self, pinch_px, landmarks, world) -> bool:
        if pinch_px is None or not math.isfinite(pinch_px):
            self.clear_observation()
            return False
        if self.palm_ratio_range is None:
            self.update_target(pinch_px)
            return True
        ratio = palm_pinch_ratio(landmarks, world)
        if ratio is None:
            self.clear_observation()
            return False
        self.pinch_px = pinch_px
        self.pinch_ratio = ratio
        self.ratios.append(ratio)
        if len(self.ratios) < self.ratios.maxlen:
            return False
        fraction = float(np.interp(median(self.ratios), self.palm_ratio_range, [0., 1.]))
        self._update_fraction(fraction)
        return True

    def _update_fraction(self, fraction):
        target = self.closed_deg + fraction * (self.open_deg - self.closed_deg)
        if self.filter_mode == 'one_euro':
            self.smoothed = self.euro_filter(target)
        else:
            self.smoothed = (self.smoothing * target + (1.0 - self.smoothing) * self.smoothed)

    def candidate(self, arm_moving: bool) -> float | None:
        self.frozen = self.hold_while_moving and arm_moving
        if not self.frozen and abs(self.smoothed - self.last_sent) >= self.deadband:
            return self.smoothed
        return None

    def committed(self, target: float) -> None:
        """Record a target only after the caller successfully sends it."""
        self.last_sent = target
