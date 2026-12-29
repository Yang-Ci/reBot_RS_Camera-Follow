"""Frame-level hand detection, tracking and depth processing."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import cv2
import numpy as np

from robot_follow.perception.depth import DepthGate, PALM_CLUSTER_SPREAD_M, REACQUISITION_DEPTH_MARGIN_M
from robot_follow.perception.palm_identity import PalmIdentity
from robot_follow.perception.ir_filter import in_ir_gripper_region, ir_gripper_detection
from robot_follow.perception.gripper_mask import GripperMask


@dataclass
class HandFrame:
    track: dict | None
    landmarks: Any
    detection_finished: float
    pixel: tuple | None = None
    world_landmarks: Any = None
    detected_hands: int | None = None
    identity_state: str = ''
    palm: object | None = None
    candidates: tuple = ()
    ambiguous_palms: tuple = ()

    @property
    def target_wait(self):
        if not self.detected_hands or self.pixel is not None:
            return ''
        if self.identity_state == 'waiting_owner':
            return '等待原手重新出现'
        if self.identity_state == 'no_valid_palm':
            return '已检测到手，掌心坐标无效'
        return '已检测到多只手，等待确认目标' if self.detected_hands > 1 else '已检测到手，等待确认目标'


class HandPipeline:
    """Combine one hand detector with short-gap tracking and a depth gate."""

    def __init__(self, *, detector, bridge, tracker_factory: Callable,
                 depth_gate: DepthGate, median_depth: Callable, project: Callable,
                 infrared: bool = False, mask_rgb_gripper: bool = False,
                 sample_palm_interior: bool = False):
        self.detector = detector
        self.bridge = bridge
        self.tracker_factory = tracker_factory
        self.tracker = tracker_factory()
        self.depth_gate = depth_gate
        self.median_depth = median_depth
        self.project = project
        self.infrared = infrared
        self.mask_rgb_gripper = mask_rgb_gripper
        self.gripper_mask = None
        self.sample_palm_interior = sample_palm_interior
        self._measured_palm = None
        self._measured_at = None

    def _interior_depth(self, depth, scale, landmarks, shape):
        """Confirm a depth cluster at distinct points inside a detected palm."""
        if depth is None or depth.shape != tuple(shape):
            return 0.0
        h, w = shape
        pixels = np.array([(landmarks[i].x * w, landmarks[i].y * h)
                           for i in (0, 5, 9, 17)])
        if not np.isfinite(pixels).all():
            return 0.0
        hull = cv2.convexHull(pixels.astype(np.float32))
        wrist, index, middle, pinky = pixels
        # Interpolate inside the palm instead of clamping off-screen points to its edge.
        knuckles = np.array([middle, .75 * index + .25 * middle, .75 * pinky + .25 * middle])
        samples = []
        for fraction in (.50, .80, .30):
            centers = np.rint(wrist + fraction * (knuckles - wrist)).astype(int)
            for u, v in centers:
                if not (2 <= u < w-2 and 2 <= v < h-2):
                    continue
                if cv2.pointPolygonTest(hull, (float(u), float(v)), True) < 2.83:
                    continue  # A full 5x5 window must fit inside the landmark hull.
                if any(abs(u-x) <= 4 and abs(v-y) <= 4 for x, y, _ in samples):
                    continue
                window = depth[v-2:v+3, u-2:u+3]
                mask = (self.gripper_mask.allowed[v-2:v+3, u-2:u+3]
                        if self.gripper_mask is not None else None)
                value = self.median_depth(window, scale, 2, 2, patch=2, allowed_mask=mask)
                if value <= 0:
                    continue
                agreement = np.abs(window * scale - value) <= PALM_CLUSTER_SPREAD_M
                if mask is not None:
                    agreement &= mask != 0
                if np.count_nonzero(agreement) >= 9:
                    samples.append((u, v, value))

        if len(samples) < 2:
            return 0.0
        # With pinhole deprojection the reconstructed palm width scales with depth.
        width_at_one_m = np.linalg.norm(np.asarray(self.project(*index, 1.0))
                                        - np.asarray(self.project(*pinky, 1.0)))
        values = sorted(z for _, _, z in samples if .025 <= z * width_at_one_m <= .12)
        for near in values:
            cluster = [z for z in values if near <= z <= near + PALM_CLUSTER_SPREAD_M]
            if len(cluster) < 2:
                continue
            z = float(np.median(cluster))
            # A nearer plausible surface and a competing majority are ambiguous.
            return z if 2 * len(cluster) > len(values) else 0.0
        return 0.0

    def reset(self, depth_filter: Callable[[float], float]) -> None:
        """Discard camera-specific tracking and filtering history after reconnect."""
        self.depth_gate.reset_reference()
        self.depth_gate.depth_filter = depth_filter
        self.bridge.reset()
        self._measured_palm = None
        self._measured_at = None
        if isinstance(getattr(self.detector, 'identity', None), PalmIdentity):
            self.detector.identity = PalmIdentity()
        self.tracker = self.tracker_factory()

    def process(self, color_image, depth_raw, depth_scale, now: float | None = None, *,
                recovery_palm=None, recovery_rival=None, keep_owner=False) -> HandFrame:
        detection_image = cv2.medianBlur(color_image, 9) if self.infrared else color_image
        if self.mask_rgb_gripper:
            h, w = color_image.shape[:2]
            if self.gripper_mask is None or (self.gripper_mask.width, self.gripper_mask.height) != (w, h):
                self.gripper_mask = GripperMask(w, h)
            detection_image = self.gripper_mask.apply_rgb(detection_image)
        identity = getattr(self.detector, 'identity', None)
        if isinstance(identity, PalmIdentity):
            identity.release_on_empty = keep_owner
            # Only a previously depth-validated track can own the wrist.
            # A distant false positive after an exit must not lock out the hand.
            identity.keep_owner = (keep_owner and self._measured_palm is not None
                                   and identity.target is not None
                                   and identity.target.visual_track is self._measured_palm.visual_track)
            identity.wrist_reference = None
            # This short-lived hint only resolves two candidates when one
            # is beyond the initial depth range. It can never veto a solo hand.
            if (keep_owner and self._measured_palm is not None
                    and now is not None and 0. < now - self._measured_at <= 1.5):
                limit = self.depth_gate.desired_depth + REACQUISITION_DEPTH_MARGIN_M
                identity.wrist_reference = (self._measured_palm, limit)
            identity.recovery_palm = recovery_palm
            identity.recovery_rival = recovery_rival
            previous = identity.target
            u, v, landmarks = self.detector.detect(detection_image, depth=depth_raw, scale=depth_scale, now=now)
            if identity.reacquired or (previous is not None and identity.target is None):
                self.tracker = self.tracker_factory()
                self.depth_gate.reset_reference()
            if identity.reacquired or (u is None and not identity.allow_bridge):
                self.bridge.reset()
        else:
            identity = None
            u, v, landmarks = self.detector.detect(detection_image)
        if self.gripper_mask is not None and self.gripper_mask.contains(u, v):
            u, v, landmarks = None, None, None
            self.bridge.reset()
        if self.infrared and ir_gripper_detection(u, v, landmarks,
                                                  color_image.shape[1], color_image.shape[0]):
            u, v, landmarks = None, None, None
            self.bridge.reset()
        detection_finished = time.perf_counter()
        bridge_image = detection_image if self.mask_rgb_gripper else color_image
        bu, bv, source = self.bridge.update(bridge_image, (u, v) if u is not None else None)
        if source == 'lk':
            u, v = bu, bv
            landmarks = None
        if self.infrared and in_ir_gripper_region(u, v, color_image.shape[1], color_image.shape[0]):
            u, v, landmarks = None, None, None
            self.bridge.reset()
        if self.gripper_mask is not None and self.gripper_mask.contains(u, v):
            u, v, landmarks = None, None, None
            self.bridge.reset()
        track = self.tracker.update((u, v) if u is not None else None)
        if track is not None:
            track['bridged'] = source == 'lk'
        now = time.monotonic() if now is None else now
        depth_m = 0.0
        center_depth = 0.0
        palm_supported = False
        if track is not None and track['lost'] == 0:
            # Sample the current image at the current palm. The smoothed pixel
            # used for projection can still be on the background during a sweep.
            ui, vi = int(round(u)), int(round(v))
            reference = self.depth_gate.sampling_reference(now)
            depth_m = self.median_depth(
                depth_raw, depth_scale, ui, vi,
                allowed_mask=self.gripper_mask.allowed if self.gripper_mask is not None else None,
                reference_depth=reference,
                max_jump=self.depth_gate.max_jump)
            center_depth = depth_m
            if self.sample_palm_interior and landmarks is not None and (
                    depth_m <= 0 or (reference > 0 and abs(depth_m - reference) > self.depth_gate.max_jump)
                    or (reference == 0 and depth_m > self.depth_gate.desired_depth + REACQUISITION_DEPTH_MARGIN_M)):
                supported = self._interior_depth(depth_raw, depth_scale, landmarks, color_image.shape[:2])
                if supported > 0:
                    depth_m, palm_supported = supported, True
        self.depth_gate.update(track, depth_m, self.project, now, palm_supported=palm_supported)
        if track is not None:
            if identity is not None:
                measured = landmarks is not None and not track.get('z3d_frozen') and depth_m > 0
                track['measured_palm'] = identity.target if measured else None
                track['other_palm'] = identity.other if measured else None
                track['measured_point'] = self.project(u, v, depth_m) if measured else None
                if (measured and track['lost'] == 0 and track.get('z3d', 0.) > 0.
                        and identity.target is not None and (identity.target.solo or identity.target.matched_owner)):
                    self._measured_palm = identity.target
                    self._measured_at = now
            track['depth_center_m'] = center_depth
            track['depth_source'] = 'palm_interior' if palm_supported else 'center' if center_depth > 0 else ''
        world = getattr(self.detector, 'world_landmarks', None) if landmarks is not None else None
        return HandFrame(track, landmarks, detection_finished, (u, v) if u is not None else None, world,
                         self.detector.detected_count if identity else None, identity.state if identity else '',
                         identity.target if identity and landmarks is not None else None,
                         identity.candidates if identity else (), identity.ambiguous_palms if identity else ())
