"""Gemini 305 capture settings and geometry without USB or robot access."""
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
import yaml

from robot_follow.hardware.camera import stream_options, frame_coverage

ROOT = Path(__file__).resolve().parents[1]


class WideStreamTests(unittest.TestCase):
    def test_wide_profiles(self):
        for fps in (30, 60):
            self.assertEqual(stream_options('d435i', fps), dict(width=848, height=480, fps=fps))
        self.assertEqual(stream_options('gemini305', 60), dict(width=848, height=480, fps=60))
        for model, fps in [('gemini305', 30), ('gemini2', 60), ('gemini336', 60), ('webcam', 30)]:
            self.assertEqual(stream_options(model, fps), dict(fps=fps))
        profile = yaml.safe_load((ROOT / 'config/follow_gemini305.yaml').read_text())
        self.assertEqual(profile['follow']['distance'], .40)

    def test_coverage_uses_camera_calibration(self):
        camera = SimpleNamespace(width=640, height=480, cx=320., cy=240.,
                                 camera_matrix=np.array([[370.24, 0, 320], [0, 370.10, 240], [0, 0, 1]]),
                                 dist_coeffs=np.zeros(8))
        angles, spans = frame_coverage(camera, .35)
        np.testing.assert_allclose(angles, [81.67, 65.92], atol=.01)
        np.testing.assert_allclose(spans, [.6050, .4539], atol=.0001)
        np.testing.assert_allclose(frame_coverage(camera, .40)[1], spans * 40 / 35)

    def setUp(self):
        pipeline = self.pipeline = Mock()
        pipeline.get_device.return_value.get_device_info.return_value.get_name.return_value = 'Orbbec Gemini 305'
        self.profile = profile = Mock()
        profile.get_width.return_value = 848
        profile.get_height.return_value = 480
        profile.get_fps.return_value = 60
        self.streams = pipeline.get_stream_profile_list.return_value
        self.streams.get_video_stream_profile.return_value = profile
        d2c = pipeline.get_d2c_depth_profile_list.return_value
        d2c.get_count.return_value = 1
        d2c.get_stream_profile_by_index.return_value = profile
        self.sdk = SimpleNamespace(Pipeline=lambda: pipeline, Config=Mock,
                                   OBSensorType=SimpleNamespace(COLOR_SENSOR=1, DEPTH_SENSOR=2),
                                   OBAlignMode=SimpleNamespace(HW_MODE=1),
                                   OBFormat=SimpleNamespace(MJPG=1, RGB=2, Y16=3), OBError=RuntimeError)
        spec = importlib.util.spec_from_file_location('wide_camera', ROOT / 'gemini2_camera.py')
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, pyorbbecsdk=self.sdk):
            spec.loader.exec_module(module)
        self.camera = module.Gemini2Camera
        self.camera._finish_initialization = Mock()
        self.camera.get_frames = Mock(return_value=(np.zeros((480, 848, 3)), np.zeros((480, 848)), .001))

    def test_color_and_aligned_depth(self):
        self.camera(**stream_options('gemini305', 60))
        self.streams.get_video_stream_profile.assert_called_once_with(848, 480, self.sdk.OBFormat.MJPG, 60)
        self.pipeline.get_d2c_depth_profile_list.assert_called_once_with(self.profile, 1)
        self.pipeline.start.assert_called_once()

    def test_no_silent_downgrade(self):
        self.profile.get_fps.return_value = 30
        with self.assertRaisesRegex(RuntimeError, '848x480'):
            self.camera(**stream_options('gemini305', 60))
        self.pipeline.start.assert_not_called()

    def test_mismatched_depth_stops_pipeline(self):
        self.camera.get_frames.return_value = (np.zeros((480, 848, 3)), np.zeros((480, 640)), .001)
        with self.assertRaisesRegex(RuntimeError, '尺寸'):
            self.camera(**stream_options('gemini305', 60))
        self.pipeline.stop.assert_called_once()
