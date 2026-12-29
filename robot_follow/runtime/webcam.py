"""Real robot webcam vision. Hand measurement never writes to the motor adapter."""
from __future__ import annotations

import time

import cv2
import numpy as np

from robot_follow.control.planar import PlanarSample
from robot_follow.perception.scheduling import vision_cores
from robot_follow.presentation.hand_rings import RING_STATES


def detect_sample(detector, frame, stamp, pinch_distance):
    _, _, landmarks = detector.detect(frame, now=stamp)
    palm = detector.identity.target
    if detector.detected_count > 1:
        return None, '请只显示一只手'
    if (landmarks is None or len(landmarks) != 21 or palm is None or not palm.solo
            or not palm.uncontested or palm.visual_track is None):
        return None, '等待单手稳定' if detector.detected_count else '手掌丢失'
    knuckles = np.array([(landmarks[k].x, landmarks[k].y) for k in (5, 9, 13, 17)])
    if not np.all((knuckles >= 0.) & (knuckles < 1.)):
        return None, '请把手掌移回画面内'
    pinch, _, _ = pinch_distance(landmarks, frame.shape)
    if not all(0 <= landmarks[k].x < 1 and 0 <= landmarks[k].y < 1 for k in (4, 8)):
        pinch = None
    return PlanarSample(tuple(knuckles.mean(axis=0)), palm.visual_track, pinch, landmarks,
                        detector.world_landmarks), ''


def publish_sample(observation, sample, reason, stamp, now, *, detected_hands=None):
    observation.planar_sample = sample
    observation.sequence += 1
    observation.observed_at = observation.arrived_at = stamp
    observation.published_at = now
    observation.processing_ms = (now - stamp) * 1000.
    observation.visible = sample is not None
    observation.record_frame({} if sample is None else {'depth_status': ''},
                             'none' if sample is None else 'rgb', target_wait=reason,
                             detected_hands=detected_hands)


def _preview(context, frame, sample, following, guide_center, motion_mode):
    palm_pixel = None
    if sample is not None:
        context.draw_landmarks(frame, sample.landmarks)
        palm_pixel = tuple(np.multiply(sample.xy, frame.shape[1::-1]))
    if context.preview_writer is not None:
        context.preview_writer.submit(frame, guide_center=guide_center, palm_pixel=palm_pixel)
    if not context.options.headless:
        if context.ring_guide is not None:
            context.ring_guide.draw(frame, center=guide_center, palm=palm_pixel)
        label = RING_STATES.get(motion_mode, 'FOLLOW') if following else 'PAUSED'
        if context.options.no_arm:
            label = 'PREVIEW'
        cv2.putText(frame, label + '   R: follow   Space: pause   Q: exit', (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, .55, (40, 225, 170), 2, cv2.LINE_AA)
        cv2.imshow('Webcam Follow', frame)
        key = cv2.waitKey(1) & 255
        if key in (27, ord('q')):
            context.run_control.quit_requested.set()
        elif key in (ord('g'), ord(' ')):
            context.pause_tracking()
        elif key in (ord('r'), ord('R')):
            with context.lock:
                control = context.run_control
                control.following = not (control.servo_failed or control.returning_home)


def run_webcam_vision(context):
    detector = context.resources.detector
    detector.identity.release_on_empty = True
    if not context.options.headless:
        cv2.namedWindow('Webcam Follow', cv2.WINDOW_NORMAL)
        context.resources.close_windows = cv2.destroyAllWindows
    with vision_cores(getattr(detector, 'backend', '') == 'gpu'):
        while not context.run_control.quit_requested.is_set() and not context.web_shutdown_requested[0]:
            if context.robot is not None and context.robot.is_stopping():
                break
            frame, _, _ = context.camera_session.get_frames()
            stamp = time.monotonic()
            sample, reason = None, '电脑摄像头无画面'
            detected_hands = None
            if frame is not None:
                stamp, _ = context.camera_session.camera.get_last_frame_timing()
                if 0 <= time.monotonic() - stamp <= .12:
                    sample, reason = detect_sample(detector, frame, stamp, context.pinch_distance_px)
                    detected_hands = detector.detected_count
                else:
                    reason = '画面过期'
            with context.lock:
                now = time.monotonic()
                if not 0 <= now - stamp <= .12:
                    sample, reason = None, '画面过期'
                    detected_hands = None
                publish_sample(context.observation, sample, reason, stamp, now, detected_hands=detected_hands)
                if context.camera_session.last_error:
                    context.run_control.following = False
                    context.control_status['error'] = '电脑摄像头中断，已暂停，请退出并检查设备'
                if context.robot is not None:
                    context.run_control.observe_hands(detected_hands, stamp, now)
                following = context.run_control.following
                motion_mode = context.control_status.get('motion_mode')
                guide_center = context.control_status.get('guide_center') if following and sample is not None else None
            if frame is None:
                if not context.options.headless:
                    cv2.waitKey(1)
                time.sleep(.03)
                continue
            if context.preview_writer is not None or not context.options.headless:
                _preview(context, frame, sample, following, guide_center, motion_mode)
