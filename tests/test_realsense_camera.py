"""Exercise D435i RGB intrinsics without a camera or the RealSense SDK."""
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from realsense_camera import RealSenseCamera


class RealSenseIntrinsicsTests(unittest.TestCase):
    def setUp(self):
        self.rs = Mock()
        self.pipeline = self.rs.pipeline.return_value
        profile = self.pipeline.start.return_value
        device = profile.get_device.return_value
        self.rs.context.return_value.query_devices.return_value = [device]
        device.first_depth_sensor.return_value.get_depth_scale.return_value = .001
        stream = profile.get_stream.return_value
        stream.stream_type.return_value = self.rs.stream.color
        sensor = Mock()
        sensor.get_stream_profiles.return_value = [stream]
        device.query_sensors.return_value = [sensor]
        self.intr = SimpleNamespace(
            width=640, height=480, fx=605.355, fy=603.805, ppx=319.673, ppy=245.812,
            model=self.rs.distortion.inverse_brown_conrady, coeffs=[0.] * 5)
        stream.as_video_stream_profile.return_value.get_intrinsics.return_value = self.intr

    def open_camera(self):
        with patch.dict(sys.modules, pyrealsense2=self.rs):
            camera = RealSenseCamera()
        self.addCleanup(camera.stop)
        return camera

    def test_zero_inverse_brown_uses_pinhole_rays(self):
        camera = self.open_camera()
        self.assertTrue(camera.has_color)
        np.testing.assert_array_equal(camera.dist_coeffs, np.zeros(5))
        pixels = np.array([[0., 0.], [319.673, 245.812], [639., 479.]])
        rays = cv2.undistortPoints(pixels[:, None, :], camera.camera_matrix,
                                   camera.dist_coeffs)[:, 0]
        expected = (pixels - [self.intr.ppx, self.intr.ppy]) / [self.intr.fx, self.intr.fy]
        np.testing.assert_allclose(rays, expected, atol=1e-12)

    def test_duplicate_rgb_exposure_does_not_count_as_a_new_measurement(self):
        camera = self.open_camera()
        frames = self.pipeline.wait_for_frames.return_value
        self.pipeline.poll_for_frames.return_value = None
        camera.align.process.side_effect = lambda sample: sample
        color = frames.get_color_frame.return_value
        color.get_frame_number.side_effect = [12, 12, 13]
        color.get_timestamp.side_effect = [400., 433.]
        color.get_data.return_value = np.zeros((2, 2, 3), np.uint8)
        frames.get_depth_frame.return_value.get_data.return_value = np.ones((2, 2), np.uint16)
        camera.get_frames()
        camera.get_frames()
        self.assertEqual(self.pipeline.wait_for_frames.call_count, 3)
        self.assertEqual(camera.align.process.call_count, 2)
        self.assertEqual(camera.dropped_frames, 1)

    def test_rejects_nonzero_or_invalid_inverse_coefficients(self):
        for coeffs in ([0., 0., 0., 0., 1e-10], [np.nan] * 5, [0.] * 4, [], None):
            with self.subTest(coeffs=coeffs):
                self.intr.coeffs = coeffs
                self.pipeline.stop.reset_mock()
                with self.assertRaisesRegex(RuntimeError, '不支持的彩色畸变模型'):
                    self.open_camera()
                self.pipeline.stop.assert_called_once_with()

    def test_unsupported_model_is_rejected_even_with_zero_coefficients(self):
        self.intr.model = self.rs.distortion.kannala_brandt4
        with self.assertRaisesRegex(RuntimeError, '不支持的彩色畸变模型'):
            self.open_camera()

    def test_existing_models_keep_their_coefficients(self):
        self.intr.coeffs = [.02, -.01, .001, -.002, .003]
        for model in ('brown_conrady', 'modified_brown_conrady', 'none'):
            with self.subTest(model=model):
                self.intr.model = getattr(self.rs.distortion, model)
                expected = np.zeros(5) if model == 'none' else self.intr.coeffs
                np.testing.assert_array_equal(self.open_camera().dist_coeffs, expected)


if __name__ == '__main__':
    unittest.main()
