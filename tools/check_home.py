#!/usr/bin/env python3
"""Read-only check of the hand arm's absolute HOME angles. No hardware or SDK."""
import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from robot_follow.configuration.joint_coordinates import load_joint_config, require_matching_home
from robot_follow.configuration.joint_limits import urdf_motor_limits


def report(project, path=None):
    config = load_joint_config(project, current=True)
    lower, upper = urdf_motor_limits(project, config)
    bounds = list(zip(lower, upper))
    print('HOME 使用 J1–J6 绝对电机角。退出回零目标为 J1–J7 各 0°。')
    print('模型偏移（度）', [math.degrees(v) for v in config['joint_offset_rad']])
    print('软限位（度）', '  '.join(f'J{i} {math.degrees(lo):.2f}…{math.degrees(hi):.2f}'
                                   for i, (lo, hi) in enumerate(bounds, 1)))
    directory = project / 'config'
    local = directory / 'home_pose.json'
    paths = [path] if path else sorted((directory / 'home_profiles').glob('*.json'))
    if path is None and local.exists():
        paths.insert(0, local)
    if not paths:
        print('尚未设置 HOME，请先在控制台输入六轴绝对角或通过重力示教保存起点。', file=sys.stderr)
        return False
    valid = True
    for source in paths:
        try:
            data = json.loads(source.read_text(encoding='utf-8'))
            angles = require_matching_home(data, config)
            name = data.get('name') or ('本机 HOME' if source == local else source.name)
            print(name, '绝对角（度）', [round(math.degrees(q), 3) for q in angles])
            outside = [f'J{i}' for i, ((lo, hi), q) in enumerate(zip(bounds, angles), 1)
                       if not lo <= q <= hi]
            if outside:
                raise ValueError('、'.join(outside) + ' 超出普通 HOME 软限位')
        except (OSError, ValueError) as exc:
            print(source.name, '检查失败，', exc, file=sys.stderr)
            valid = False
    print('仅检查文件和关节软限位，未连接机械臂，未验证实物零点或路径。')
    return valid


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='只读检查 HOME 绝对角和软限位，不连接机械臂')
    parser.add_argument('--home-file', type=Path, help='只检查指定的 HOME 文件')
    args = parser.parse_args()
    try:
        sys.exit(0 if report(ROOT, args.home_file) else 1)
    except ValueError as exc:
        sys.exit(str(exc))
