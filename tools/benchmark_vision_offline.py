#!/usr/bin/env python3
"""Replay moving MediaPipe test photos through the 305 vision loop without hardware.

Supply thumb_up.jpg, victory.jpg and right_hands.jpg from
https://storage.googleapis.com/mediapipe-assets/ in the given directory.
Depth is constant. No camera SDK, arm controller or network service is started.
"""
import argparse
import json
import sys
import time
import tempfile
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot_follow.control.timing import CameraTimestampCalibrator
from robot_follow.perception.depth import DepthGate
from robot_follow.perception.hand import (LKPalmBridge, OneEuroFilter, PalmDetector, PalmTracker,
                                          get_median_depth, pinch_distance_px, pixel_to_3d)
from robot_follow.perception.pipeline import HandPipeline
from robot_follow.runtime.cli import parse_args
from robot_follow.runtime.control import RunControl
from robot_follow.runtime.observation import TargetObservation
from robot_follow.runtime.vision import VisionContext, VisionOptions, run_vision
from web_camera_preview import CameraPreviewWriter


def moving_frames(path, alternating=False):
    raw = cv2.imread(str(path))
    if raw is None:
        raise ValueError(f'Cannot read {path}')
    h, w = raw.shape[:2]
    photo = cv2.resize(raw, (round(w * 240 / h), 240))
    h, w = photo.shape[:2]
    if w > 648:
        raise ValueError('Image too wide for motion test')
    frames = []
    for phase in np.arange(40) * np.pi / 20:
        img = np.full((480, 848, 3), 127, np.uint8)
        u = round(424 + 100 * np.sin(phase)) - w // 2
        v = round(240 + 42 * np.cos(phase)) - h // 2
        img[v:v+h, u:u+w] = photo
        if alternating and len(frames) >= 20:
            # In right_hands.jpg the original target occupies the right half.
            img[v:v+h, u:u+w//2] = 255
        frames.append(cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 88])[1])
    return frames


class Replay:
    """A paced latest-frame source and a recorder at the observation output."""
    def __init__(self, frames, count, fps, legacy):
        self.frames, self.count, self.fps, self.legacy = frames, count, fps, legacy
        self.camera = self
        self.control = RunControl(following=True)
        self.depth = np.full((480, 848), 4000, np.uint16)
        self.rows = []
        self.index = -16  # warm up both tracking and GPU kernels
        self.start = None

    def get_frames(self):
        self.index += 1
        if self.index == 0:
            self.start = time.monotonic()
        if self.index >= 0 and self.fps:
            wait = self.start + self.index / self.fps - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            self.index = max(self.index, int((time.monotonic() - self.start) * self.fps))
        if self.index >= self.count:
            self.control.quit_requested.set()
            return None, None, None
        self.release = (self.start + self.index / self.fps if self.fps and self.index >= 0
                        else time.monotonic())
        return cv2.imdecode(self.frames[self.index % len(self.frames)], cv2.IMREAD_COLOR), self.depth, .0001

    def log(self, row):
        end = time.monotonic()
        if self.index >= 0:
            row['phase'] = self.index % 40
            self.rows.append((row, end, (end - self.release) * 1000))
        if self.legacy:
            time.sleep(.005)  # emulate the previous headless delay after publication
        if self.index + 1 >= self.count:
            self.control.quit_requested.set()

    def summary(self, name, hands):
        elapsed = self.rows[-1][1] - self.start
        if self.fps:
            elapsed = max(elapsed, self.count / self.fps)
        rows = [r for r, _, _ in self.rows]
        latency = [ms for _, _, ms in self.rows]
        def expected(row):
            return hands if hands else (2 if row['phase'] < 20 else 1)

        wrong = sum(r['selected_index'] != '' and r['u'] < 424 + 100 * np.sin(r['phase'] * np.pi / 20)
                    for r in rows) if not hands else 0
        return dict(sample=name, backend=rows[0]['backend'], input_fps=self.fps,
                    frames=len(rows), skipped=self.count-len(rows), fps=round(len(rows)/elapsed, 2),
                    detect_mean_ms=round(float(np.mean([r['detect_ms'] for r in rows])), 2),
                    latency_p50_ms=round(float(np.median(latency)), 2),
                    latency_p95_ms=round(float(np.percentile(latency, 95)), 2),
                    expected_count=sum(r['detected_hands'] == expected(r) for r in rows),
                    wrong_target=int(wrong),
                    selected=sum(r['selected_index'] != '' for r in rows),
                    rgb_fps=round(sum(r['hand_source'] == 'rgb' for r in rows)/elapsed, 2),
                    waiting_single=sum(r['identity_state'] == 'waiting_single' for r in rows),
                    bridged=sum(r['hand_source'] == 'lk' for r in rows))


def benchmark(replay, detector, preview):
    pipeline = HandPipeline(
        detector=detector, bridge=LKPalmBridge(max_frames=30), tracker_factory=PalmTracker,
        depth_gate=DepthGate(desired_depth=.4, max_jump=.08, max_step=.05, freeze_seconds=.2,
                             depth_filter=OneEuroFilter(.75, .03), direct_palm_depth=True),
        median_depth=get_median_depth, sample_palm_interior=True,
        project=lambda u, v, z: pixel_to_3d(u, v, z, 414, 414, 424, 240))
    options = VisionOptions(headless=True, web_control=True, no_arm=True, follow_enabled=True,
                            gripper_enabled=False, infrared=False, desired_u=424, desired_v=240,
                            move_speed_threshold=0., camera_hw_timestamp=False,
                            depth_filter_cutoff=.75, depth_filter_beta=.03, camera_paced=True)
    run_vision(VisionContext(
        options=options, camera_session=replay, control_status={'joint_speed': 0.},
        draw_landmarks=None, draw_palm=None, hand_pipeline=pipeline, lock=Lock(),
        gripper_mapper=SimpleNamespace(pinch_px=None, pinch_ratio=None, last_sent=0.),
        observation=TargetObservation(guard_pinch=True), pinch_distance_px=pinch_distance_px,
        preview_writer=preview, resources=SimpleNamespace(frame_recorder=replay), robot=None,
        run_control=replay.control, timestamp_calibrator=CameraTimestampCalibrator(),
        pause_tracking=None, web_shutdown_requested=[False], one_euro_filter=OneEuroFilter))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('images', type=Path)
    parser.add_argument('--preview', action='store_true', help='include web preview encoding')
    parser.add_argument('--frames', type=int, default=300)
    parser.add_argument('--fps', type=int, default=60, help='0 for unpaced throughput')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--legacy', action='store_true', help='CPU with the old 5 ms delay')
    mode.add_argument('--backend', choices=['cpu', 'auto', 'gpu'])
    args = parser.parse_args()
    if args.frames < 1 or args.fps < 0:
        parser.error('frames must be positive and fps nonnegative')
    backend = 'cpu' if args.legacy else args.backend or parse_args(['--camera', 'gemini305']).detector_backend
    failed = False
    for name, hands in [('thumb_up', 1), ('victory', 1), ('right_hands', 2), ('second_enters', None)]:
        filename = 'right_hands' if hands is None else name
        frames = moving_frames(args.images / (filename + '.jpg'), alternating=hands is None)
        replay = Replay(frames, args.frames, args.fps, args.legacy)
        with tempfile.TemporaryDirectory() as folder:
            detector = PalmDetector(backend=backend, lock_target=True)
            preview = CameraPreviewWriter(folder + '/frame.jpg', stabilize=True) if args.preview else None
            try:
                benchmark(replay, detector, preview)
            finally:
                if preview:
                    preview.close()
                detector.close()
        result = replay.summary(name, hands)
        print(json.dumps(result), flush=True)
        if hands == 2 and (result['selected'] or result['bridged'] or result['waiting_single'] != result['frames']):
            failed = True
        if hands is None and not any(r['detected_hands'] == 2 for r, _, _ in replay.rows):
            failed = True
        if hands != 2 and (not result['selected'] or result['wrong_target']):
            failed = True
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
