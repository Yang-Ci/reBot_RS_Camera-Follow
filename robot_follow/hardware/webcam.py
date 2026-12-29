"""Computer-mounted colour cameras, local to the robot host (Linux UVC)."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re
import threading
import time


def _read(path):
    try:
        return path.read_text(encoding='utf-8').strip()
    except (OSError, UnicodeError):
        return ''


def _devices(root=Path('/sys/class/video4linux')):
    """Inspect sysfs only. Never probe a busy camera or accept an arbitrary path."""
    for entry in sorted(root.glob('video[0-9]*'), key=lambda p: p.name):
        if not re.fullmatch(r'video\d+', entry.name) or _read(entry / 'index') != '0':
            continue
        interface = (entry / 'device').resolve()
        usb = interface.parent
        vendor, product = _read(usb / 'idVendor'), _read(usb / 'idProduct')
        name = _read(usb / 'product') or _read(entry / 'name')
        labels = ' '.join((name, _read(entry / 'name'), _read(interface / 'interface')))
        if not name or not vendor or not product or vendor.lower() == '2bc5':
            continue
        if re.search(r'realsense|orbbec|gemini|infrared|depth|\bir\b|metadata|stereo', labels, re.I):
            continue
        identity = '|'.join((str(interface), vendor, product, _read(usb / 'serial'), name))
        serial = 'uvc-' + hashlib.sha256(identity.encode()).hexdigest()[:16]
        yield {'name': name, 'serial': serial, 'model': 'webcam'}, '/dev/' + entry.name


def list_webcams():
    return [info for info, _ in _devices()]


def _select(serial):
    devices = [(info, node) for info, node in _devices() if serial is None or serial == info['serial']]
    if len(devices) != 1:
        raise ValueError('请选择一台在线的电脑彩色摄像头，可在真机控制中刷新相机列表')
    return devices[0]


class WebcamCamera:
    """Keep only the latest mirrored BGR image. No depth or invented intrinsics."""

    image_stream = 'webcam'
    has_color = True

    def __init__(self, *, serial=None, fps=30):
        if fps != 30:
            raise ValueError('电脑摄像头仅支持 30 FPS 采集配置')
        info, self.node = _select(serial)
        self.camera_serial = info['serial']
        self.device_name = info['name']
        self._ready = threading.Condition()
        self._end = threading.Event()
        self._error = None
        self._pending = None
        self._stamp = None
        self._thread = threading.Thread(target=self._capture, name='uvc-capture', daemon=True)
        self._thread.start()
        try:
            first, _, _ = self._next(4.)
            if first is None:
                raise RuntimeError('电脑摄像头首帧超时，请检查设备和其他程序占用')
            self.height, self.width = first.shape[:2]
        except BaseException:
            self.stop()
            raise

    def _capture(self):
        import cv2
        capture = None
        try:
            capture = cv2.VideoCapture(self.node, cv2.CAP_V4L2)
            if not capture.isOpened() or _select(self.camera_serial)[1] != self.node:
                raise RuntimeError('无法打开所选电脑摄像头，请检查设备和其他程序占用')
            for prop, value in ((cv2.CAP_PROP_FRAME_WIDTH, 640), (cv2.CAP_PROP_FRAME_HEIGHT, 480),
                                (cv2.CAP_PROP_FPS, 30), (cv2.CAP_PROP_BUFFERSIZE, 1)):
                capture.set(prop, value)
            size = None
            while not self._end.is_set():
                ok, frame = capture.read()
                stamp = time.monotonic()
                if (not ok or frame is None or frame.ndim != 3 or frame.shape[2] != 3
                        or frame.size == 0 or (size is not None and frame.shape != size)):
                    raise RuntimeError('电脑摄像头彩色流中断或分辨率改变')
                size = frame.shape
                mirrored = cv2.flip(frame, 1)
                with self._ready:
                    self._pending = (mirrored, stamp)
                    self._ready.notify_all()
        except Exception as exc:
            with self._ready:
                self._error = str(exc)
                self._ready.notify_all()
        finally:
            if capture is not None:
                capture.release()

    def _next(self, timeout):
        with self._ready:
            self._ready.wait_for(lambda: self._pending is not None or self._error or self._end.is_set(),
                                 timeout=timeout)
            if self._error:
                raise RuntimeError(self._error)
            if self._pending is None or self._end.is_set():
                return None, None, None
            frame, self._stamp = self._pending
            self._pending = None
        return frame, None, None

    def get_frames(self):
        return self._next(.15)

    def get_last_frame_timing(self):
        return self._stamp, 'host_monotonic'

    def stop(self):
        self._end.set()
        with self._ready:
            self._ready.notify_all()
        self._thread.join(timeout=1.)
