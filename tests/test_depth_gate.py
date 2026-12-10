"""Depth gate regression checks, independent of camera SDKs."""
import unittest
from unittest import mock

from robot_follow.perception.depth import DepthGate


def project(u, v, depth):
    return u * depth, v * depth, depth


def track(lost=0):
    return {'u': 0.1, 'v': 0.2, 'lost': lost, 'x3d': 0., 'y3d': 0., 'z3d': 0.}


class DepthGateTests(unittest.TestCase):
    def setUp(self):
        self.gate = DepthGate(desired_depth=.35, max_jump=.08, max_step=.05,
                              freeze_seconds=.3, depth_filter=lambda value: value)

    def acquire(self):
        for i in range(5):
            observation = track()
            self.gate.update(observation, .4, project, 1 + .01 * i)
        return observation

    def test_five_consistent_frames_required_and_background_rejected(self):
        for i in range(4):
            observation = track()
            self.gate.update(observation, .4, project, 1 + .01 * i)
            self.assertEqual(observation['z3d'], 0)
        observation = track()
        self.gate.update(observation, .4, project, 1.04)
        self.assertAlmostEqual(observation['z3d'], .4)
        self.gate.reset_reference()
        for i in range(6):
            observation = track()
            self.gate.update(observation, .8, project, 2 + .01 * i)
            self.assertEqual(observation['z3d'], 0)
        self.assertEqual(self.gate.reacquisition, [])

    def test_short_invalid_depth_freezes_and_then_expires(self):
        self.acquire()
        observation = track()
        self.gate.update(observation, 0., project, 1.1)
        self.assertTrue(observation['z3d_frozen'])
        self.assertEqual(observation['z3d'], .35)
        self.assertAlmostEqual(observation['x3d'], .04)
        self.gate.update(observation, 0., project, 1.5)
        self.assertFalse(observation['z3d_frozen'])
        self.assertEqual(observation['z3d'], 0.)

    def test_sustained_background_never_becomes_reference_and_near_palm_recovers(self):
        self.gate.freeze_seconds = .2
        for fps in (30, 60, 100):
            with self.subTest(fps=fps):
                self.gate.reset_reference()
                self.gate.depth_filter = mock.Mock(side_effect=lambda depth: depth)
                self.acquire()
                for i in range(100):
                    now = 1.04 + (i + 1) / fps
                    observation = track()
                    self.gate.update(observation, 1.35, project, now)
                    if now - 1.04 <= self.gate.freeze_seconds:
                        self.assertTrue(observation['z3d_frozen'])
                    else:
                        self.assertEqual(observation['z3d'], 0.)
                self.assertEqual(self.gate.reference, 0.)
                self.assertEqual(observation['depth_status'], '超出初始距离')
                self.gate.depth_filter.reset.assert_called_once()
                for i in range(5):
                    observation = track()
                    self.gate.update(observation, .38, project, now + (i + 1) / fps)
                    self.assertAlmostEqual(observation['z3d'], 0. if i < 4 else .38)

    def test_direct_mode_uses_measured_palm_now_and_bounds_each_jump(self):
        self.gate.direct_palm_depth = True
        sample = track()
        sample['bridged'] = True
        self.gate.update(sample, .4, project, 1)
        self.assertEqual(sample['z3d'], 0.)
        sample['bridged'] = False
        self.gate.update(sample, 1.25, project, 1.02)
        self.assertEqual(sample['z3d'], 0.)
        self.gate.update(sample, .4, project, 1.04)
        self.assertEqual(sample['z3d'], .4)
        self.gate.update(sample, .65, project, 1.06)
        self.assertTrue(sample['z3d_frozen'])
        self.gate.update(sample, .65, project, 1.08, palm_supported=True)
        self.assertFalse(sample['z3d_frozen'])
        self.assertAlmostEqual(sample['z3d'], .45)

    def test_normal_depth_updates_still_limit_step(self):
        self.acquire()
        observation = track()
        self.gate.update(observation, .47, project, 1.05)
        self.assertFalse(observation['z3d_frozen'])
        self.assertAlmostEqual(observation['z3d'], .45)

    def test_supported_palm_motion_resumes_with_a_bounded_depth_step(self):
        self.acquire()
        observation = track()
        for i, depth in enumerate((.53, .52, .525)):
            self.gate.update(observation, depth, project, 1.06 + i*.025, palm_supported=True)
            self.assertEqual(observation['z3d_frozen'], i < 2)
        self.assertEqual(observation['depth_status'], '掌内多帧确认')
        self.assertAlmostEqual(observation['z3d'], .45)

    def test_jump_votes_require_recent_consistent_measured_palm_samples(self):
        for middle, lost, bridged, supported, last_t in (
                (.488, 0, False, True, 1.12), (.52, 1, False, True, 1.12),
                (.52, 0, True, True, 1.12), (.52, 0, False, False, 1.12),
                (.52, 0, False, True, 1.23), (.63, 0, False, True, 1.12)):
            with self.subTest(middle=middle, lost=lost, bridged=bridged, supported=supported, t=last_t):
                self.gate.reset_reference()
                self.acquire()
                self.gate.update(track(), .53, project, 1.055, palm_supported=True)
                partial = track(lost)
                partial['bridged'] = bridged
                self.gate.update(partial, middle, project, 1.09, palm_supported=supported)
                observation = track()
                self.gate.update(observation, .53, project, last_t, palm_supported=True)
                self.assertTrue(observation['z3d_frozen'])

    def test_reacquisition_requires_consecutive_measured_frames(self):
        observation = track()
        for i, value in enumerate((.4, .4, .4, .4, 0., .4, .4, .4, .4)):
            self.gate.update(observation, value, project, 1.0 + i*.03)
            self.assertEqual(observation['z3d'], 0.)
        observation['bridged'] = True
        self.gate.update(observation, .4, project, 1.3)
        self.assertEqual(observation['z3d'], 0.)
        self.assertEqual(self.gate.reacquisition, [])

    def test_short_loss_retains_reference_long_loss_resets(self):
        self.acquire()
        self.gate.update(track(lost=2), 0, project, 1.10)
        self.assertAlmostEqual(self.gate.reference, .4)
        self.assertEqual(self.gate.sampling_reference(1.5), 0)
        self.gate.update(track(lost=6), 0, project, 1.5)
        self.assertEqual(self.gate.reference, 0)

    def test_diagnostics_distinguish_invalid_depth_jump_and_tracking_loss(self):
        observation = track()
        self.gate.update(observation, .4, project, 1.)
        self.assertEqual(observation['depth_status'], '建立深度参考')
        self.acquire()
        observation = track()
        self.gate.update(observation, 0., project, 1.1)
        self.assertEqual(observation['depth_status'], '深度样本无效')
        observation = track()
        self.gate.update(observation, .7, project, 1.11)
        self.assertEqual(observation['depth_status'], '深度跳变拒绝')
        self.assertAlmostEqual(observation['depth_raw_m'], .7)
        observation = track(lost=1)
        self.gate.update(observation, 0., project, 1.12)
        self.assertEqual(observation['depth_status'], '追踪丢失')


if __name__ == '__main__':
    unittest.main()
