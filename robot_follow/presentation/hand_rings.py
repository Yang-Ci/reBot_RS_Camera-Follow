"""Project the servo's angular thresholds onto a display copy of the image."""
import math

import cv2
import numpy as np

from robot_follow.control.hand_rings import HandRings, webcam_focal_px


RING_STATES = {
    'standby': 'HOLD - move outside the blue ring',
    'confirming': 'CONFIRMING',
    'planar_limit': 'HOLD - 10 cm target limit',
    'hold': 'HOLD',
}


class RingGuide:
    def __init__(self, size, matrix, distortion):
        self.size = np.asarray(size, dtype=float)
        self.center = matrix[:2, 2].copy()
        theta = np.arange(144) * (2. * math.pi / 144)
        directions = np.column_stack((np.cos(theta), np.sin(theta)))

        def contour(angle):
            xyz = np.column_stack((directions * math.tan(angle), np.ones(len(theta))))
            pixels, _ = cv2.projectPoints(xyz, np.zeros(3), np.zeros(3), matrix, distortion)
            return pixels[:, 0] - self.center

        self.outer = contour(HandRings.outer)
        self.inner = contour(HandRings.inner)

    @classmethod
    def for_camera(cls, model, camera):
        if model == 'd435i':
            return cls((camera.width, camera.height), camera.camera_matrix, camera.dist_coeffs)
        if model == 'webcam':
            w, h = camera.width, camera.height
            f = webcam_focal_px(w)
            return cls((w, h), np.array([[f, 0., w/2], [0., f, h/2], [0., 0., 1.]]), None)
        return None

    def draw(self, image, *, center=None, palm=None):
        # The UVC controller supplies normalized coordinates for its moving
        # virtual cursor. The wrist guide always uses the optical principal point.
        origin = self.center if center is None else np.asarray(center) * self.size
        outer = np.rint(self.outer + origin).astype(np.int32)
        inner = np.rint(self.inner + origin).astype(np.int32)
        dashes = [outer[i:i+6] for i in range(0, len(outer), 9)]
        shadow = (30, 24, 12)
        for thickness, blue, mint in ((4, shadow, shadow), (2, (255, 172, 104), (193, 213, 72))):
            cv2.polylines(image, dashes, False, blue, thickness, cv2.LINE_AA)
            cv2.polylines(image, [inner], True, mint, thickness, cv2.LINE_AA)
        cv2.circle(image, tuple(np.rint(origin).astype(int)), 2, (255, 255, 255), -1, cv2.LINE_AA)
        if palm is not None:
            point = tuple(np.rint(palm).astype(int))
            cv2.circle(image, point, 5, shadow, -1, cv2.LINE_AA)
            cv2.circle(image, point, 4, (64, 211, 255), -1, cv2.LINE_AA)
