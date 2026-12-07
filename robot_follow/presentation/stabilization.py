"""Small, causal background-motion correction for display frames."""
import math

import cv2
import numpy as np


class PreviewStabilizer:
    # Four independent tiles prevent a moving hand in one area from steering the view.
    size = (240, 160)
    zoom = 1.05

    def __init__(self):
        self.window = cv2.createHanningWindow((120, 80), cv2.CV_32F)
        self.previous = None
        self.shape = None
        self.stamp = None
        self.offset = np.zeros(2)
        self.angle_deg = 0.

    def _background_transform(self, gray, shape):
        """Fit a similarity to features distributed across the background."""
        before = self.previous
        points = cv2.goodFeaturesToTrack(before, 72, .015, 9)
        if points is None or len(points) < 12:
            return None
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(before, gray, points, None,
                                                      winSize=(15, 15), maxLevel=2)
        if tracked is None:
            return None
        good = status.ravel().astype(bool)
        src, dst = points[good, 0, :], tracked[good, 0, :]
        if len(src) < 12:
            return None
        # Fit in undistorted pixel aspect, even though the preview thumbnail is 240x160.
        h, w = shape
        scale = np.array([w/self.size[0], h/self.size[1]], dtype=np.float32)
        matrix, mask = cv2.estimateAffinePartial2D(src*scale, dst*scale, method=cv2.RANSAC,
                                                   ransacReprojThreshold=2.0*max(scale), maxIters=100)
        if matrix is None or mask is None or not np.isfinite(matrix).all():
            return None
        inliers = src[mask.ravel().astype(bool)]
        if len(inliers) < max(10, .65*len(src)):
            return None
        quadrants = (inliers[:, 0] >= self.size[0]/2).astype(int) + 2*(inliers[:, 1] >= self.size[1]/2)
        if np.count_nonzero(np.bincount(quadrants, minlength=4) >= 3) < 3:
            return None
        if not .97 <= np.linalg.norm(matrix[0, :2]) <= 1.03:
            return None
        center = np.array([(w-1)/2, (h-1)/2])
        motion = (matrix[:, :2] @ center + matrix[:, 2] - center) / (w, h)
        return motion, math.degrees(math.atan2(matrix[0, 1], matrix[0, 0]))

    def _tile_translation(self, gray):
        shifts = []
        for y in (0, 80):
            for x in (0, 120):
                tile = gray[y:y+80, x:x+120]
                before = self.previous[y:y+80, x:x+120]
                if tile.std() < 4. or before.std() < 4.:
                    continue
                shift, confidence = cv2.phaseCorrelate(before.astype(np.float32), tile.astype(np.float32), self.window)
                if confidence > .30 and np.all(np.isfinite(shift)):
                    shifts.append(shift)
        # Express correction as a fraction of the frame, shared by RGB and depth.
        motion = np.zeros(2)
        if len(shifts) >= 3:
            median = np.median(shifts, axis=0)
            agreeing = np.linalg.norm(np.asarray(shifts) - median, axis=1) < 1.5
            if np.count_nonzero(agreeing) >= 3:
                motion = np.median(np.asarray(shifts)[agreeing], axis=0) / self.size
        return motion

    def update(self, image, stamp):
        small = cv2.resize(image, self.size, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        dt = stamp - self.stamp if self.stamp is not None else 0.
        if self.previous is None or self.shape != image.shape[:2] or not 0 < dt <= .35:
            self.offset[:] = 0.
            self.angle_deg = 0.
        else:
            transform = self._background_transform(gray, image.shape[:2])
            motion, turn = (self._tile_translation(gray), 0.) if transform is None else transform
            if np.max(np.abs(motion)) > .06 or abs(turn) > 5.:
                self.offset[:] = 0.
                self.angle_deg = 0.
            else:
                decay = math.exp(-dt / .30)
                self.offset = np.clip((self.offset - motion) * decay, -.02, .02)
                self.angle_deg = float(np.clip((self.angle_deg - turn) * decay, -1.5, 1.5))
        self.previous, self.stamp, self.shape = gray, stamp, image.shape[:2]

    def render(self, image, *, depth=False):
        # Construct the inverse map in RGB coordinates, then normalize it to
        # the current pane. Depth uses exactly the same field of view as RGB.
        h, w = self.shape
        theta = math.radians(self.angle_deg)
        c, s = math.cos(theta), math.sin(theta)
        extent = np.array([abs(c) + abs(s)*h/w, abs(c) + abs(s)*w/h])
        margin = np.maximum(0., .5*(1. - extent/self.zoom))
        shift = np.clip(self.offset, -margin, margin)
        ih, iw = image.shape[:2]
        linear = np.array([[c, -s*(iw/w)/(ih/h)], [s*(ih/h)/(iw/w), c]]) / self.zoom
        center = np.array([(iw-1)/2, (ih-1)/2])
        matrix = np.column_stack((linear, center - linear @ center - shift*(iw, ih)))
        interpolation = cv2.INTER_NEAREST if depth else cv2.INTER_LINEAR
        return cv2.warpAffine(image, matrix, (iw, ih), flags=interpolation | cv2.WARP_INVERSE_MAP,
                              borderMode=cv2.BORDER_CONSTANT)
