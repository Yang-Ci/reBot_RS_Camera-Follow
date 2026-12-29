"""Absolute J1–J6 motor targets, independent of the pose at startup."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .joint_limits import finite_vector, j6_limits

PROJECT = Path(__file__).resolve().parents[2]
ABSOLUTE_JOINT_SPACE = 'motor_absolute_rad'


def joint_config_path(project=PROJECT):
    config = Path(project) / 'config'
    local = config / 'joint_offset.local.json'
    return local if local.exists() or local.is_symlink() else config / 'joint_offset.json'


def load_joint_config(project=PROJECT, *, current=False):
    path = joint_config_path(project)
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError(f'无法读取关节模型配置 {path.name}，请检查本机配置') from exc
    if not isinstance(data, dict) or not finite_vector(data.get('joint_offset_rad'), 6):
        raise ValueError('模型修正必须是 6 个有限弧度值')
    if current:
        model_reference(data)
    return data


def model_reference(calibration):
    """Identify the active model for a live session, including optional custom limits."""
    offsets = calibration.get('joint_offset_rad')
    shifts = calibration.get('j1_j5_limit_shift_rad', [0.] * 5)
    if not finite_vector(offsets, 6) or not finite_vector(shifts, 5):
        raise ValueError('请核实六轴模型修正和 J1–J5 限位参考角')
    # Calibrating back to the arm's fixed zero needs no change history.
    # Keep the stricter checks for installations that *moved* the origin.
    stamp = calibration.get('zero_changed_at')
    if 'zero_changed_at' in calibration or 'encoder_shift_rad' in calibration or any(shifts):
        if not isinstance(stamp, str) or not stamp.strip() or 'j1_j5_limit_shift_rad' not in calibration:
            raise ValueError('自定义电机零点需要写零记录和 J1–J5 限位参考角')
    if stamp is not None or 'j6_travel' in calibration:
        j6_limits(calibration, -float('inf'), float('inf'))
    values = [*offsets, *shifts]
    if 'j6_travel' in calibration:
        travel = calibration['j6_travel']
        values.extend((travel['min_deg'], travel['max_deg']))
    payload = json.dumps([stamp, *map(float, values)], allow_nan=False).encode()
    reference = {'calibration_id': hashlib.sha256(payload).hexdigest()}
    if stamp is not None:
        reference['zero_changed_at'] = stamp
    return reference


def home_reference(calibration):
    """Only a deliberately shifted origin needs a per-file calibration binding."""
    reference = model_reference(calibration)
    coordinates = {'joint_space': ABSOLUTE_JOINT_SPACE}
    if 'zero_changed_at' in reference:
        coordinates.update(reference)
    return coordinates


def require_matching_home(data, calibration):
    """Read absolute radians. Original hand profiles already stored this same vector."""
    if not isinstance(data, dict) or not finite_vector(data.get('home_joint_pos'), 6):
        raise ValueError('HOME 文件必须包含 6 个有限关节角')
    if data.get('joint_space', ABSOLUTE_JOINT_SPACE) != ABSOLUTE_JOINT_SPACE:
        raise ValueError('HOME 必须使用 J1–J6 的绝对电机角（弧度）')
    reference = home_reference(calibration)
    if any(data.get(k) != reference.get(k) for k in ('zero_changed_at', 'calibration_id')):
        raise ValueError('HOME 未绑定当前自定义零点，请重新示教或核实绝对角度后另存')
    return data['home_joint_pos']


def load_home(path, calibration):
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError) as exc:
        raise ValueError('无法读取 HOME 文件，请先在本机设置 HOME') from exc
    return require_matching_home(data, calibration)
