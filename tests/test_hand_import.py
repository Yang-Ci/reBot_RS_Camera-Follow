"""Legacy hand-detection imports retain the model path and mutable settings."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class HandImportTests(unittest.TestCase):
    def test_legacy_alias_model_path_and_frame_timestamps(self):
        code = r'''
import sys, types
from pathlib import Path
from unittest.mock import patch
import numpy as np
mp = types.ModuleType('mediapipe'); mp.__path__ = []
tasks = types.ModuleType('mediapipe.tasks'); tasks.__path__ = []
python = types.ModuleType('mediapipe.tasks.python'); python.__path__ = []
vision = types.ModuleType('mediapipe.tasks.python.vision')
tasks.python = python; python.vision = vision
sys.modules.update({'mediapipe': mp, 'mediapipe.tasks': tasks,
                    'mediapipe.tasks.python': python, 'mediapipe.tasks.python.vision': vision})
import palm_detection
from robot_follow.perception import hand
assert palm_detection is hand
assert Path(hand.MODEL_PATH) == Path.cwd() / 'config' / 'hand_landmarker.task'
palm_detection.PALM_FILTER = 'ema'
assert hand.PALM_FILTER == 'ema'

# Consecutive frames can share a millisecond; VIDEO mode requires strict order.
timestamps = []
detector = hand.PalmDetector.__new__(hand.PalmDetector)
detector._timestamp_ms = 0
detector.identity = None
detector.detector = types.SimpleNamespace(
    detect_for_video=lambda image, timestamp: (
        timestamps.append(timestamp) or types.SimpleNamespace(hand_landmarks=[], hand_world_landmarks=[])))
mp.ImageFormat = types.SimpleNamespace(SRGB=object())
mp.Image = lambda **kwargs: object()
frame = np.zeros((2, 2, 3), dtype=np.uint8)
with patch.object(hand.time, 'monotonic', side_effect=[100.0, 100.0, 99.0, 101.0]):
    for _ in range(4):
        assert detector.detect(frame) == (None, None, None)
assert timestamps == [100000, 100001, 100002, 101000], timestamps

# A GPU that fails its first inference must be released before CPU fallback.
from unittest.mock import Mock
python.BaseOptions = types.SimpleNamespace(Delegate=types.SimpleNamespace(GPU='gpu', CPU='cpu'))
gpu = Mock()
gpu.detect_for_video.side_effect = RuntimeError('EGL unavailable')
cpu = Mock()
with patch.object(hand.PalmDetector, '_create', side_effect=[gpu, cpu]), patch('os.path.exists', return_value=True):
    recovered = hand.PalmDetector(backend='auto', lock_target=True)
    assert recovered.backend == 'cpu' and recovered.detector is cpu
    assert recovered.identity is not None and recovered.detected_count == 0
    gpu.close.assert_called_once()
    cpu.detect_for_video.assert_not_called()
with patch.object(hand.PalmDetector, '_create', return_value=gpu), patch('os.path.exists', return_value=True):
    try:
        hand.PalmDetector(backend='gpu', lock_target=True)
    except RuntimeError:
        pass
    else:
        raise AssertionError('forced GPU should report the failure')

# Losing features on one side must not shift the estimated center.
bridge = hand.LKPalmBridge()
frame = np.zeros((128, 128, 3), dtype=np.uint8)
bridge.update(frame, (60, 60))
translated = bridge._pts + np.float32([4, 2])
status = np.uint8([0, 1, 1, 0, 1, 1, 0, 1, 1])
with patch.object(hand.cv2, 'calcOpticalFlowPyrLK', return_value=(translated, status, None)):
    assert bridge.update(frame, None) == (64., 62., 'lk')
'''
        env = os.environ.copy()
        env['PYTHONUTF8'] = '1'
        result = subprocess.run([sys.executable, '-c', code], cwd=ROOT, env=env,
                                capture_output=True, text=True, encoding='utf-8', errors='replace')
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == '__main__':
    unittest.main()
