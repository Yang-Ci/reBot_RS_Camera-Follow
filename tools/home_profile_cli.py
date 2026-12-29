#!/usr/bin/env python3
"""Validate and save a named HOME using the project robot model, without CAN."""
import json
import sys
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robot_follow.configuration.joint_coordinates import model_reference
from robot_follow.configuration.joint_limits import finite_vector
from robot_follow.runtime.home_profiles import profile_path, save_profile


def validate(pose):
    from rebot_adapter import validate_home_workspace
    with (ROOT / 'config/follow.yaml').open(encoding='utf-8') as stream:
        workspace = yaml.safe_load(stream)['workspace']
    return validate_home_workspace(pose, workspace)


def main():
    try:
        data = json.load(sys.stdin)
        if not isinstance(data, dict) or set(data) not in ({'name', 'degrees'}, {'name', 'degrees', 'calibration_id'}):
            raise ValueError('HOME 数据格式无效')
        from rebot_adapter import current_calibration
        calibration = current_calibration()
        identity = model_reference(calibration)['calibration_id']
        if data.get('calibration_id', identity) != identity:
            raise ValueError('模型修正或限位已变化，请重新核实 HOME')
        profile_path(ROOT / 'config/home_profiles', data['name'])
        degrees = data['degrees']
        if not finite_vector(degrees, 6):
            raise ValueError('请输入 6 个有效关节角度')
        pose, position = validate(np.deg2rad(degrees))
        if sys.argv[1:] == ['--check']:
            result = {'valid': True, 'calibration_id': identity}
        elif not sys.argv[1:]:
            path = save_profile(ROOT / 'config/home_profiles', data['name'], pose, position, current_calibration())
            result = {'id': path.stem, 'name': data['name'].strip(), 'degrees': np.rad2deg(pose).tolist()}
        else:
            raise ValueError('无效操作')
        print('HOME_JSON=' + json.dumps(result, ensure_ascii=False), flush=True)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        print('HOME_ERROR=' + str(exc), file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
