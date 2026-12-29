#!/usr/bin/env python3
"""
HOME 位姿示教工具（B601 RS）
==============================
键盘微动机械臂到一个顺手的位置，按空格采样，回零确认通过且失能指令成功后保存。
palm_follow_grasp.py 启动时会加载它作为 HOME
（初始位姿 + 硬墙自动回退位姿）。

按键：
  1~6   选择关节
  +/-   按住微动当前关节（每步 2°）
  空格  保存当前位置为 HOME 并退出
  Q/Esc 不保存退出

安全：
  - 微动速度 6°/s，全部限制在软限位内
  - 保存时会打印 FK TCP 位置，请确认它在你想要的工作区中心附近
  - 退出走标准安全流程（保持 → 缓慢回零 → 失能）
"""

import os
import sys
import yaml
import time

import numpy as np

from pynput import keyboard as pynput_kb

# 项目根目录（tools/ 的上一级）加入模块搜索路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rebot_adapter import RebotAdapter, current_calibration, clamp_recovery_target
from robot_follow.runtime.home_profiles import save_default, validate_home_samples

HOME_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                         "config", "home_pose.json")
JOG_STEP = np.deg2rad(2.0)
JOG_SPEED = 6.0


def main():
    with open(os.path.join(os.path.dirname(HOME_FILE), 'follow.yaml'), encoding='utf-8') as stream:
        workspace = yaml.safe_load(stream)['workspace']

    state = {"joint": 0, "save": False, "quit": False}
    pressed = set()

    def on_press(key):
        try:
            c = key.char
            if c in '123456':
                state["joint"] = int(c) - 1
                print(f"当前关节: J{c}")
            elif c in ('+', '='):
                pressed.add('+')
            elif c == '-':
                pressed.add('-')
            elif c in ('q', 'Q'):
                state["quit"] = True
        except AttributeError:
            if key == pynput_kb.Key.space:
                state["save"] = True
            elif key == pynput_kb.Key.esc:
                state["quit"] = True

    def on_release(key):
        try:
            pressed.discard(key.char)
            if key.char in ('+', '='):
                pressed.discard('+'); pressed.discard('=')
        except (AttributeError, KeyError):
            pass

    listener = pynput_kb.Listener(on_press=on_press, on_release=on_release)

    print("""
[HOME 示教] 键盘微动到顺手位置：
  1~6 选关节 | +/- 微动 | 空格 保存并退出 | Q/Esc 不保存退出
  建议：TCP 在基座正前方 25~35cm、高度 30~40cm、相机视野开阔的位置
""")

    candidate = None
    robot = RebotAdapter()
    try:
        listener.start()
        time.sleep(1.0)
        while not state["quit"] and not robot.is_stopping():
            if '+' in pressed or '-' in pressed:
                d = (1.0 if '+' in pressed else 0.0) - (1.0 if '-' in pressed else 0.0)
                current = robot.get_command_pos()
                q = current.copy()
                q[state["joint"]] += d * JOG_STEP
                q = clamp_recovery_target(current, q, robot.q_min, robot.q_max)
                robot.move_to_joints(q, speed_deg_s=JOG_SPEED, wait=False, allow_limit_recovery=True)
                time.sleep(0.15)

            if state["save"]:
                state["save"] = False
                robot.hold()
                samples, stamps = [], []
                for i in range(7):
                    if state["quit"] or robot.is_stopping():
                        return
                    q, stamp, _ = robot.read_teaching_feedback(startup=True)
                    samples.append(q)
                    stamps.append(stamp)
                    if i < 6:
                        time.sleep(.08)
                try:
                    candidate = validate_home_samples(
                        samples, stamps, time.monotonic(), robot.q_min, robot.q_max,
                        lambda value: robot.tcp_pose_and_jacobian(value, np.zeros(3))[0], workspace)
                except ValueError as exc:
                    print(f'未记录 HOME，{exc}')
                    continue
                print(f'已记录实测关节角 {np.rad2deg(candidate[0]).round(2).tolist()}°，等待回零确认')
                break
            time.sleep(0.02)
    finally:
        try:
            listener.stop()
            if not robot.is_stopping():
                robot.hold()
                time.sleep(.3)
        finally:
            robot.stop_from_position_hold()
    if candidate is not None and not state['quit']:
        backup = save_default(HOME_FILE, *candidate, current_calibration())
        print(f'已保存 {HOME_FILE}')
        if backup:
            print(f'原 HOME 备份 {backup}')


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n已取消（机械臂将由 rebot_control 平滑回零）")
    except Exception as e:
        print(f"\n错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
