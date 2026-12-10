"""Exercise palm filtering and display stabilization."""
import unittest

import cv2
import numpy as np

from robot_follow.perception.palm_stabilizer import PalmStabilizer
from robot_follow.presentation.stabilization import PreviewStabilizer


class StabilizationTests(unittest.TestCase):
    def test_stationary_noise_fast_motion_and_discontinuous_frames(self):
        smooth = PalmStabilizer()
        raw, filtered = [], []
        for i in range(90):
            point = np.array([.001 * (-1)**i, 0., .35])
            raw.append(point)
            out = smooth.update(point, i, i/30)
            filtered.append(out)
            np.testing.assert_array_equal(smooth.update(point, i, i/30), out)
        self.assertLess(np.std(np.array(filtered)[10:, 0]), .5 * np.std(np.array(raw)[10:, 0]))
        fast = point + [.02, .01, 0.]
        np.testing.assert_array_equal(smooth.update(fast, 90, 3.), fast)
        after_gap = fast + [.001, 0., .001]
        np.testing.assert_array_equal(smooth.update(after_gap, 91, 3.5), after_gap)
        smooth.reset()
        np.testing.assert_array_equal(smooth.update(point, 1, 0.), point)

    def test_three_frame_median_rejects_isolated_spike_and_accepts_real_motion(self):
        smooth = PalmStabilizer(median_of_three=True)
        rest, moved = np.array([0., 0., .35]), np.array([.05, -.05, .42])
        for seq in range(3):
            smooth.update(rest, seq, seq * .02)
        for _ in range(5):
            np.testing.assert_array_equal(smooth.update(moved, 3, .06), rest)
        np.testing.assert_array_equal(smooth.update(rest, 4, .08), rest)
        smooth.update(rest, 5, .10)
        np.testing.assert_array_equal(smooth.update(moved, 6, .12), rest)
        np.testing.assert_array_equal(smooth.update(moved, 7, .14), moved)
        np.testing.assert_array_equal(smooth.update(rest, 8, 1.), rest)

    def test_preview_reduces_roll_and_ignores_local_motion(self):
        rng = np.random.default_rng(44)
        img = cv2.GaussianBlur(rng.integers(0, 255, (480, 640, 3), dtype=np.uint8), (3, 3), 0)
        st = PreviewStabilizer()
        turns = [0, 1., -1., .7, -.7, .9, -.9]
        residual = []
        for i, angle in enumerate(turns):
            rot = cv2.getRotationMatrix2D((319.5, 239.5), angle, 1.)
            moved = cv2.warpAffine(img, rot, (640, 480), borderMode=cv2.BORDER_REFLECT)
            st.update(moved, i*.1)
            residual.append(abs(angle + st.angle_deg))
            light = np.full((240, 320), 500, dtype=np.uint16)
            self.assertEqual(st.render(light, depth=True).min(), 500)
        self.assertLess(np.mean(residual), .5*np.mean(np.abs(turns)))
        st.update(img, 2.)
        foreground = img.copy()
        foreground[20:220, 25:260] = np.roll(foreground[20:220, 25:260], 7, axis=1)
        st.update(foreground, 2.1)
        self.assertLess(abs(st.angle_deg), .15)

    def test_preview_reduces_translation_and_preserves_depth_classes(self):
        rng = np.random.default_rng(73)
        texture = cv2.GaussianBlur(rng.integers(0, 255, (320, 480, 3), dtype=np.uint8), (3, 3), 0)
        stabilizer = PreviewStabilizer()
        errors = []
        dx_values = [0., 4., -4., 3., -3., 4., -4.]
        for i, dx in enumerate(dx_values):
            moved = cv2.warpAffine(texture, np.float32([[1, 0, dx], [0, 1, 0]]), (480, 320),
                                   borderMode=cv2.BORDER_REFLECT)
            stabilizer.update(moved, i / 10)
            view = stabilizer.render(moved)
            gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)[40:-40, 40:-40].astype(np.float32)
            if i == 0:
                reference = gray
            else:
                errors.append(abs(cv2.phaseCorrelate(reference, gray)[0][0]))
        self.assertLess(np.mean(errors), np.mean(np.abs(dx_values[1:])) * .6)
        depth = np.full((160, 240), 500, np.uint16)
        depth[:, :120] = 0
        corrected = stabilizer.render(depth, depth=True)
        np.testing.assert_array_equal(np.unique(corrected), [0, 500])
        self.assertEqual(corrected.shape, depth.shape)
        stabilizer.update(texture, 3.)
        np.testing.assert_array_equal(stabilizer.offset, [0., 0.])


if __name__ == '__main__':
    unittest.main()
