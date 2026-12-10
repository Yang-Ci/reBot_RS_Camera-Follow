"""Timestamped smoothing of small camera-space palm displacements."""
from collections import deque
import math

import numpy as np


class PalmStabilizer:
    # Offline Gemini 305 fit. See tools/tune_palm_filter.py.
    def __init__(self, cutoff_hz=4., full_speed_mps=.27, *, median_of_three=False):
        if (not math.isfinite(cutoff_hz) or cutoff_hz <= 0
                or not math.isfinite(full_speed_mps) or full_speed_mps <= .035):
            raise ValueError("Invalid palm smoothing cutoff or speed")
        self.cutoff_hz = cutoff_hz
        self.full_speed_mps = full_speed_mps
        self.window = deque(maxlen=3) if median_of_three else None
        self.reset()

    def reset(self):
        if self.window is not None:
            self.window.clear()
        self.position = None
        self.sequence = None
        self.stamp = None

    def update(self, point, sequence, stamp):
        if sequence == self.sequence and self.position is not None:
            return self.position.copy()
        dt = stamp - self.stamp if self.stamp is not None else 0.
        if self.window is not None:
            if not 0 < dt <= .12:
                self.window.clear()
            self.window.append(point.copy())
            if len(self.window) == 3:
                point = np.median(self.window, axis=0)
        output = point.copy()
        if self.position is not None and 0 < dt <= .12:
            delta = point - self.position
            distance = float(np.linalg.norm(delta))
            # Increase responsiveness with speed, independently of frame rate.
            speed = distance / dt
            blend = min(1., max(0., (speed - .035) / (self.full_speed_mps - .035)))
            residual = math.exp(-2. * math.pi * self.cutoff_hz * dt) * (1. - blend)
            if distance > 0.:
                output -= min(residual, .0025 / distance) * delta
        self.position, self.sequence, self.stamp = output, sequence, stamp
        return output.copy()
