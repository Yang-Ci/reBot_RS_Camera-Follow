"""Best-effort, bounded preview of frames already acquired by the controller."""
import os
import queue
import threading
import time

import cv2
import numpy as np

from robot_follow.presentation.stabilization import PreviewStabilizer


def compose_depth_preview(color, depth, depth_scale):
    """Put the complete RGB and depth frames side by side with separate captions."""
    height, width = color.shape[:2]
    pane = np.zeros_like(color)
    try:
        scale = float(depth_scale)
    except (TypeError, ValueError, OverflowError):
        scale = 0.
    valid_any = False
    if depth is not None and depth.ndim == 2 and depth.size and np.isfinite(scale) and scale > 0:
        meters = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST).astype(np.float32) * scale
        valid = np.isfinite(meters) & (meters >= .15) & (meters <= 1.5)
        valid_any = valid.any()
        normalized = np.clip(np.where(valid, meters, .15) - .15, 0., 1.35) / 1.35
        pane = cv2.applyColorMap(np.uint8((1. - normalized) * 255.), cv2.COLORMAP_TURBO)
        pane[~valid] = 0
    header = max(24, round(width * .06))
    output = np.zeros((height + header, 2 * width, 3), dtype=np.uint8)
    output[header:, :width] = color
    output[header:, width:] = pane
    for x, label in ((0, 'RGB'), (width, 'DEPTH  0.15-1.5 m' if valid_any else 'DEPTH  NO DATA')):
        cv2.putText(output, label, (x + 5, int(header * .76)), cv2.FONT_HERSHEY_SIMPLEX,
                    header / 48., (245, 245, 245), max(1, header // 20), cv2.LINE_AA)
    return output


class CameraPreviewWriter:
    def __init__(self, path, fps=10, *, stabilize=False, rgb_only=False, ring_guide=None):
        self.ring_guide = ring_guide
        self.rgb_only = rgb_only
        self.stabilizer = PreviewStabilizer() if stabilize else None
        self.path = path
        self.period = 1.0 / fps
        self.last_submit = 0.0
        self.capture_started = None
        self.capture_count = 0
        self.capture_fps = None
        self.frames = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name='camera-preview', daemon=True)
        self.thread.start()

    def submit(self, frame, depth=None, depth_scale=None, *, guide_center=None, palm_pixel=None):
        now = time.monotonic()
        if self.capture_started is None:
            self.capture_started = now
        self.capture_count += 1
        elapsed = now - self.capture_started
        if elapsed >= 1.0:
            self.capture_fps = self.capture_count / elapsed
            self.capture_count = 0
            self.capture_started = now
        if now - self.last_submit < self.period or self.stop_event.is_set():
            return
        self.last_submit = now
        try:
            self.frames.put_nowait((frame.copy(),
                                    None if depth is None else depth.copy(),
                                    depth_scale, self.capture_fps, now, guide_center, palm_pixel))
        except queue.Full:
            pass

    def _run(self):
        temporary = self.path + '.tmp'
        while not self.stop_event.is_set():
            try:
                frame, depth, depth_scale, capture_fps, stamp, center, palm = self.frames.get(timeout=.2)
            except queue.Empty:
                continue
            try:
                if self.stabilizer is not None:
                    self.stabilizer.update(frame, stamp)
                # Stabilize the guide with the same transformation as the palm,
                # without including either overlay in background motion estimation.
                if self.ring_guide is not None:
                    self.ring_guide.draw(frame, center=center, palm=palm)
                if self.stabilizer is not None:
                    frame = self.stabilizer.render(frame)
                    if depth is not None and depth.ndim == 2 and depth.size:
                        depth = self.stabilizer.render(depth, depth=True)
                preview = frame if self.rgb_only else compose_depth_preview(frame, depth, depth_scale)
                ok, encoded = cv2.imencode('.jpg', preview, [cv2.IMWRITE_JPEG_QUALITY, 75])
                if ok and not self.stop_event.is_set():
                    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                    with os.fdopen(fd, 'wb') as output:
                        output.write(encoded.tobytes())
                    os.replace(temporary, self.path)
                    if capture_fps is not None:
                        with open(self.path + '.fps.tmp', 'w', encoding='ascii') as output:
                            output.write(f'{capture_fps:.1f}')
                        os.replace(self.path + '.fps.tmp', self.path + '.fps')
            except Exception as exc:
                print(f'[网页相机] 预览写入失败: {exc}', flush=True)
                break
        for path in (temporary, self.path, self.path + '.fps.tmp', self.path + '.fps'):
            try:
                os.unlink(path)
            except OSError:
                pass

    def close(self):
        self.stop_event.set()
        self.thread.join(timeout=1.0)


class StartupCameraPreview:
    """Own camera reads during HOME; relinquish it before the tracking loop."""
    def __init__(self, camera, writer):
        self.camera = camera
        self.writer = writer
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name='startup-camera-preview', daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop_event.is_set():
            try:
                color, depth, scale = self.camera.get_frames()
                if color is not None:
                    self.writer.submit(color, depth, scale)
                else:
                    self.stop_event.wait(.01)
            except Exception as exc:
                print(f'[网页相机] 初始化期间读取失败: {exc}', flush=True)
                break

    def stop(self):
        self.stop_event.set()
        self.thread.join(timeout=2.0)
        return not self.thread.is_alive()
