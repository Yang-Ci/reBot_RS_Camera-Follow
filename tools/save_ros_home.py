#!/usr/bin/env python3
"""Save a stationary ROS-held arm pose as the follow application's HOME.

Reads the existing controller only; never sends a movement, enable or home
command. The controller must already hold position with gravity mode stopped.
"""
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))
from auto_calibrate_camera import robot_fk
from ros_calibration_client import RosCalibrationArm
from robot_follow.runtime.home_profiles import save_default, validate_home_pose


def validate(samples, q_min, q_max, fk, workspace):
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 2 or samples.shape[0] < 5 or samples.shape[1] != 6 or not np.all(np.isfinite(samples)):
        raise ValueError('关节反馈不足或无效')
    if np.max(np.ptp(samples, axis=0)) > np.deg2rad(0.3):
        raise ValueError('机械臂尚未稳定，不能保存 HOME')
    return validate_home_pose(samples[-1], q_min, q_max, fk, workspace)


def main():
    with (ROOT / 'config' / 'follow.yaml').open() as f:
        workspace = yaml.safe_load(f)['workspace']
    arm = RosCalibrationArm()
    try:
        samples = []
        for _ in range(7):
            samples.append(arm.get_current_pos())
            time.sleep(0.25)
        q, p = validate(samples, arm.q_min, arm.q_max,
                        lambda value: robot_fk(arm, value)[:3, 3], workspace)
        print('HOME 关节角（度）:', np.rad2deg(q).round(2).tolist(), flush=True)
        print('法兰位置（米）:', p.round(4).tolist(), flush=True)
        from rebot_adapter import current_calibration
        backup = save_default(ROOT / 'config' / 'home_pose.json', q, p, current_calibration())
        print('已保存 HOME:', ROOT / 'config' / 'home_pose.json', flush=True)
        if backup:
            print('原 HOME 备份:', backup, flush=True)
    finally:
        arm.stop()

if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print('保存 HOME 失败:', exc, file=sys.stderr)
        sys.exit(1)
