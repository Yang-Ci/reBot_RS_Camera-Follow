"""Verify configuration precedence and motion limits without hardware."""
from pathlib import Path
import unittest
from types import SimpleNamespace

from robot_follow.configuration.follow import FollowConfiguration
from robot_follow.configuration.motion import resolve_motion_options
from robot_follow.configuration.validation import validate_follow_cfg


def args(**overrides):
    values = dict(camera='gemini2', distance=None, gain=None, gain_x=None,
                  max_vel=None, fps=None, color_exposure=None)
    values.update(overrides)
    return SimpleNamespace(**values)


class MotionOptionsTests(unittest.TestCase):
    def setUp(self):
        self.profile = dict(distance=.35, gain=2., gain_x=1.5, max_vel=.5,
                            fps=60, color_exposure_ms=6.)

    def test_profile_defaults_and_camera_specific_values(self):
        options = resolve_motion_options(args(), self.profile)
        self.assertEqual(options.gains, (1.5, 2., 2.))
        self.assertEqual(options.camera_fps, 60)
        self.assertEqual(options.color_exposure_ms, 6.)
        d435i = resolve_motion_options(args(camera='d435i'), self.profile)
        self.assertEqual(d435i.camera_fps, 30)
        self.assertEqual(d435i.color_exposure_ms, 0.)

    def test_command_line_overrides_profile(self):
        options = resolve_motion_options(args(distance=.4, gain=1., gain_x=.8,
                                               max_vel=.1, fps=30, color_exposure=4.), self.profile)
        self.assertEqual(options.desired_depth, .4)
        self.assertEqual(options.gains, (.8, 1., 1.))
        self.assertEqual((options.max_velocity, options.camera_fps, options.color_exposure_ms), (.1, 30, 4.))
        self.assertEqual(self.profile['distance'], .35)

    def test_unsafe_overrides_are_rejected(self):
        for changes in (dict(distance=.1), dict(distance=float('nan')),
                        dict(gain=4.), dict(gain_x=0.), dict(max_vel=.8),
                        dict(max_vel=float('nan')), dict(fps=15)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                resolve_motion_options(args(**changes), self.profile)

    def test_auto_mit_gain_only_for_gemini305_at_tested_speed_with_cache(self):
        profile = dict(self.profile, mit_velocity_gain='auto', feedback_cache=True, max_vel=.70)
        self.assertEqual(resolve_motion_options(args(camera='gemini305'), profile).mit_velocity_gain, .15)
        for overrides in (dict(camera='gemini305', max_vel=.10),
                          dict(camera='gemini305', max_vel=.25),
                          dict(camera='gemini336')):
            with self.subTest(overrides=overrides):
                self.assertEqual(resolve_motion_options(args(**overrides), profile).mit_velocity_gain, 0.)
        profile['feedback_cache'] = False
        self.assertEqual(resolve_motion_options(args(camera='gemini305'), profile).mit_velocity_gain, 0.)

    def test_numeric_mit_gain_overrides_speed_profile(self):
        profile = dict(self.profile, mit_velocity_gain=0., feedback_cache=True, max_vel=.70)
        self.assertEqual(resolve_motion_options(args(camera='gemini305'), profile).mit_velocity_gain, 0.)
        profile['mit_velocity_gain'] = .15
        self.assertEqual(resolve_motion_options(args(max_vel=.10), profile).mit_velocity_gain, .15)

    def test_mit_gain_config_validation(self):
        path = Path(__file__).resolve().parents[1] / 'config/follow.yaml'
        cfg = FollowConfiguration().load_follow_cfg(path)
        for gain, cache in [('auto', True), ('auto', False), (0., False), (.15, True)]:
            cfg['follow'].update(mit_velocity_gain=gain, feedback_cache=cache)
            validate_follow_cfg(cfg)
        for gain, cache in [('0.15', True), (True, True), (.51, True), (.15, False)]:
            with self.subTest(gain=gain, cache=cache), self.assertRaises(ValueError):
                cfg['follow'].update(mit_velocity_gain=gain, feedback_cache=cache)
                validate_follow_cfg(cfg)


if __name__ == '__main__':
    unittest.main()
