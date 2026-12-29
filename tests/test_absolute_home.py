"""Offline checks of the six motor angles, model offsets and local HOME binding."""
import copy
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from hand_fixtures import add_calibration, calibration
from robot_follow.configuration.joint_limits import j6_limits, motor_limits, urdf_motor_limits
from robot_follow.configuration.joint_coordinates import (
    joint_config_path, model_reference, home_reference, load_joint_config, load_home,
    require_matching_home)
from robot_follow.runtime.home_profiles import save_default, save_profile, validate_home_pose
from tools.check_home import report


class AbsoluteHomeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cal = add_calibration(self.root)
        self.saved = self.root / 'config/home_pose.json'
        self.lo = np.deg2rad([-160, 0, 0, -90, -90, -180])
        self.hi = np.deg2rad([160, 180, 180, 90, 90, 180])
        self.pose = np.deg2rad([-15, 20, 30, 7, 6, -35])
        self.workspace = {'min': [-1, -1, 0], 'max': [1, 1, 1], 'max_radius': 1}

    def test_shipped_model_uses_the_hardware_zero_on_every_axis(self):
        path = Path(__file__).resolve().parents[1] / 'config/joint_offset.json'
        joint_config_path(self.root).write_bytes(path.read_bytes())
        config = load_joint_config(self.root, current=True)
        self.assertEqual(config['joint_offset_rad'], [0.] * 6)
        self.assertEqual(config['joint_offset_deg'], [0.] * 6)
        self.assertEqual(home_reference(config), {'joint_space': 'motor_absolute_rad'})
        self.assertEqual(require_matching_home({'home_joint_pos': self.pose.tolist()}, config),
                         self.pose.tolist())

    def test_fixed_zero_accepts_original_hand_format_without_calibration_history(self):
        fixed = {'joint_offset_rad': [.01, -.02, .03, 0., .02, .04], 'timestamp': 'old'}
        joint_config_path(self.root).write_text(json.dumps(fixed))
        self.saved.write_text(json.dumps({'home_joint_pos': self.pose.tolist()}))
        original = self.saved.read_bytes()
        current = load_joint_config(self.root, current=True)
        np.testing.assert_array_equal(load_home(self.saved, current), self.pose)
        self.assertEqual(self.saved.read_bytes(), original)
        lo, hi = motor_limits(self.lo, self.hi, current)
        np.testing.assert_allclose(lo, self.lo + math.radians(10.))
        np.testing.assert_allclose(hi, self.hi - math.radians(10.))

    def test_fixed_home_is_an_absolute_target_even_if_model_corrections_change(self):
        fixed = {'joint_offset_rad': [.02] * 6}
        saved = save_profile(self.root / 'config/home_profiles', '固定', self.pose, [.1, .2, .3], fixed)
        save_default(self.saved, self.pose, [.1, .2, .3], fixed)
        updated = {'joint_offset_rad': [-.03] * 6, 'j6_travel': {'min_deg': -80, 'max_deg': 90}}
        self.assertNotEqual(model_reference(fixed), model_reference(updated))
        for path in [self.saved, saved]:
            data = json.loads(path.read_text())
            self.assertEqual(data['joint_space'], 'motor_absolute_rad')
            self.assertNotIn('zero_changed_at', data)
            self.assertNotIn('calibration_id', data)
            np.testing.assert_array_equal(load_home(path, updated), self.pose)
        lo, hi = motor_limits(self.lo, self.hi, updated)
        np.testing.assert_allclose(np.rad2deg([lo[5], hi[5]]), [-70., 80.])

    def test_relative_or_incompatible_coordinates_are_never_reinterpreted(self):
        fixed = {'joint_offset_rad': [0.] * 6}
        legacy = {'home_joint_pos': self.pose.tolist()}
        for mode in ['relative', 'model', 'degrees', None]:
            with self.subTest(mode=mode), self.assertRaisesRegex(ValueError, '绝对电机角'):
                require_matching_home(dict(legacy, joint_space=mode), fixed)
        with self.assertRaisesRegex(ValueError, '未绑定'):
            require_matching_home(legacy, self.cal)
        with self.assertRaisesRegex(ValueError, '未绑定'):
            require_matching_home(dict(legacy, **home_reference(self.cal)), fixed)

    def test_incomplete_or_malformed_optional_travel_never_widens_limits(self):
        fixed = {'joint_offset_rad': [0.] * 6}
        for extra in ({'j6_travel': None}, {'j6_travel': {'min_deg': -90.}},
                      {'j6_travel': {'min_deg': -90., 'max_deg': 0.}},
                      {'j1_j5_limit_shift_rad': [0., 0., .1, 0., 0.]},
                      {'zero_changed_at': 'new'}, {'encoder_shift_rad': [.1] * 6}):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                model_reference(dict(fixed, **extra))

    def test_limits_follow_shift_and_verified_travel_only(self):
        self.cal['j1_j5_limit_shift_rad'] = [-.02, -.005, 0., .01, 0.]
        for degrees in (0., -172., 189.):
            self.cal['joint_offset_rad'][5] = math.radians(degrees)
            before = copy.deepcopy(self.cal)
            for _ in range(2):
                lo, hi = motor_limits(self.lo, self.hi, self.cal)
                np.testing.assert_allclose(lo[:5], self.lo[:5] + math.radians(10) + [.02, .005, 0, 0, 0])
                np.testing.assert_allclose(hi[:5], self.hi[:5] - math.radians(10) - [0, 0, 0, .01, 0])
                np.testing.assert_allclose(np.rad2deg([lo[5], hi[5]]), [-75, 85])
                self.assertEqual(before, self.cal)
        np.testing.assert_allclose(np.rad2deg(j6_limits(self.cal, math.radians(-70), math.radians(78))),
                                   [-60, 68])

    def test_invalid_or_stale_reference_blocks_motion(self):
        for change in ({'zero_changed_at': 'old'}, {'min_deg': -10}, {'max_deg': 0},
                       {'max_deg': float('inf')}, {'min_deg': True}):
            data = copy.deepcopy(self.cal)
            data['j6_travel'].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                home_reference(data)
        for name in ('zero_changed_at', 'j6_travel', 'j1_j5_limit_shift_rad', 'joint_offset_rad'):
            data = copy.deepcopy(self.cal)
            del data[name]
            with self.subTest(key=name), self.assertRaises(ValueError):
                home_reference(data)
        with self.assertRaises(ValueError):
            motor_limits(self.lo, self.hi, dict(self.cal, j1_j5_limit_shift_rad=[0, 0, 0, 10, 0]))

    def test_home_stores_raw_angles_and_rejects_changed_reference(self):
        self.cal['joint_offset_rad'][5] = math.radians(147.)
        for _ in range(2):
            saved = save_profile(self.root / 'config/home_profiles', '抓取', self.pose, [.1, .2, .3], self.cal)
            actual = load_home(saved, self.cal)
            np.testing.assert_array_equal(actual, self.pose)
        data = json.loads(saved.read_text())
        for key in ('joint_offset_rad', 'j1_j5_limit_shift_rad', 'zero_changed_at', 'j6_travel'):
            different = copy.deepcopy(self.cal)
            if key == 'zero_changed_at':
                different[key] = different['j6_travel'][key] = 'second'
            elif key == 'j6_travel':
                different[key]['max_deg'] -= 1
            else:
                different[key][0] += .001
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, '未绑定'):
                require_matching_home(data, different)
        del data['calibration_id']
        with self.assertRaisesRegex(ValueError, '未绑定'):
            require_matching_home(data, self.cal)

    def test_j6_must_fit_before_fk_even_with_valid_offsets(self):
        lo, hi = motor_limits(self.lo, self.hi, self.cal)
        for angle in [-75., 85.]:
            self.pose[5] = math.radians(angle)
            validate_home_pose(self.pose, lo, hi, lambda _: [.1, .2, .3], self.workspace)
            self.pose[5] += math.copysign(.001, angle)
            with self.assertRaisesRegex(ValueError, 'J6'):
                validate_home_pose(self.pose, lo, hi, lambda _: self.fail('unexpected FK'), self.workspace)

    def test_offline_report_handles_empty_install_and_named_home_only(self):
        self.saved.unlink()
        project = Path(__file__).resolve().parents[1]
        (self.root / 'assets').symlink_to(project / 'assets', target_is_directory=True)
        with patch('builtins.print') as output:
            self.assertFalse(report(self.root))
            self.assertIn('尚未设置 HOME', str(output.call_args_list))
            save_profile(self.root / 'config/home_profiles', '起点', self.pose, [.1, .2, .3], self.cal)
            self.assertTrue(report(self.root))
            self.assertFalse(report(self.root, self.saved))
        self.assertFalse(self.saved.exists())

    def test_offline_report_does_not_modify_home_or_model(self):
        project = Path(__file__).resolve().parents[1]
        model = joint_config_path(self.root)
        model.write_text(json.dumps({'joint_offset_rad': [.03] * 6}))
        self.saved.write_text(json.dumps({'home_joint_pos': self.pose.tolist()}))
        original = {p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()}
        with patch.dict('os.environ', {'REBOT_URDF_PATH': str(project / 'assets/robot/description/urdf/ReBot_Arm_RS.urdf')}):
            with patch('builtins.print') as output:
                self.assertTrue(report(self.root))
            self.assertIn('绝对角', str(output.call_args_list))
            self.assertEqual(original, {p:p.read_bytes() for p in self.root.rglob('*') if p.is_file()})
            self.saved.write_text(json.dumps({'home_joint_pos': [0.] * 6}))
            with patch('builtins.print'):
                self.assertFalse(report(self.root))

    def test_local_model_takes_priority_and_never_falls_back_on_error(self):
        project = Path(__file__).resolve().parents[1]
        (self.root / 'assets').symlink_to(project / 'assets', target_is_directory=True)
        original_path = joint_config_path(self.root)
        original, home = original_path.read_bytes(), self.saved.read_bytes()
        fresh = calibration()
        fresh['joint_offset_rad'][1] += .01
        with patch.dict('os.environ', {'REBOT_URDF_PATH': str(project / 'assets/robot/description/urdf/ReBot_Arm_RS.urdf')}):
            (self.root / 'config/joint_offset.local.json').write_text(json.dumps(fresh))
            lo, hi = urdf_motor_limits(self.root, fresh)
            self.assertLess(lo[5], 0.)
            self.assertGreater(hi[5], 0.)
        self.assertEqual(original_path.read_bytes(), original)
        self.assertEqual(self.saved.read_bytes(), home)
        self.assertEqual(load_joint_config(self.root, current=True), fresh)
        with self.assertRaisesRegex(ValueError, '未绑定'):
            load_home(self.saved, fresh)
        joint_config_path(self.root).write_text('invalid')
        with self.assertRaises(ValueError):
            load_joint_config(self.root)

    def test_default_backup_keeps_original_on_write_failure(self):
        original = self.saved.read_bytes()
        with patch('robot_follow.runtime.home_profiles.os.replace', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                save_default(self.saved, self.pose, [.1, .2, .3], self.cal)
        self.assertEqual(self.saved.read_bytes(), original)
        self.assertFalse(list(self.saved.parent.glob('.home-*.tmp')))
        backup = save_default(self.saved, self.pose, [.1, .2, .3], self.cal)
        self.assertEqual(backup.read_bytes(), original)
        np.testing.assert_array_equal(load_home(self.saved, self.cal), self.pose)


if __name__ == '__main__':
    unittest.main()
