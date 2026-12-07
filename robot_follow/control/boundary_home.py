"""Return to the selected HOME along the SDK's synchronized joint-space path."""
import math
import time

import numpy as np

from robot_follow.control.table_safety import MIN_JOINT6_HEIGHT_M, feedback_error


class CachedFeedbackGap(RuntimeError):
    """A missing or expired cached joint sample during a HOME return."""


def workspace_braking(command, actual, velocity, settings):
    """Scale outward motion approaching a face or the cylindrical soft wall."""
    scale = 1.
    trigger = ''
    for pos in (command, actual):
        radius = np.linalg.norm(pos[:2])
        outward = np.dot(pos[:2], velocity[:2]) / radius if radius > 1e-6 else 0.
        faces = [(settings.workspace_radius - radius, outward, '水平半径')]
        for i, axis in enumerate('XYZ'):
            faces.append((pos[i] - settings.workspace_min[i], -velocity[i], axis + '下限'))
            faces.append((settings.workspace_max[i] - pos[i], velocity[i], axis + '上限'))
        for gap, speed, face in faces:
            if speed <= 1e-6 or gap >= .045:
                continue
            scale = min(scale, max(0., gap / .045))
            if gap <= min(.022, max(.003, speed * .12)):
                trigger = face
    return scale, trigger


def check_return_position(p, lo, hi, radius, source):
    if p.shape != (3,) or not np.all(np.isfinite(p)):
        raise ValueError(f'{source}路径坐标无效')
    limits = [('桌面高度', p[2], MIN_JOINT6_HEIGHT_M, p[2] <= MIN_JOINT6_HEIGHT_M),
              ('水平半径', np.linalg.norm(p[:2]), radius, np.linalg.norm(p[:2]) > radius)]
    for i, axis in enumerate('XYZ'):
        limits.extend(((axis+'下限', p[i], lo[i], p[i] < lo[i]),
                       (axis+'上限', p[i], hi[i], p[i] > hi[i])))
    for label, value, bound, outside in limits:
        if outside:
            raise ValueError(f'{source}路径触及{label}，位置 {value*1000:.1f} mm，边界 {bound*1000:.1f} mm')


def return_at_boundary(context, settings, reason):
    control = context.control
    robot = context.robot
    with context.lock:
        if not control.following or control.quit_requested.is_set() or context.stop_ctrl.is_set():
            return
        control.following = control.gesture_start_allowed = False
        control.returning_home = True
        control.cancel_home.clear()
        context.control_status.update(active=False, joint_speed=0., error=f'{reason}，正在返回 HOME')

    def cancelled():
        while not context.web_commands.empty():
            if context.web_commands.get_nowait() is False:
                control.cancel_home.set()
        return (control.cancel_home.is_set() or context.stop_ctrl.is_set()
                or control.quit_requested.is_set() or robot.is_stopping())

    def position(q):
        p, _, _ = context.compute_tcp_fk_and_jacobian(robot, q)
        return np.asarray(p)

    def feedback():
        sampler = context.feedback_sampler
        if sampler is None:
            raise RuntimeError('实际关节反馈采样器不可用')
        sample = sampler.snapshot()
        if sample is None and getattr(sampler, 'cached', False):
            raise CachedFeedbackGap('实际关节缓存缺失或过期')
        fault = feedback_error(sample, time.monotonic())
        if fault:
            raise RuntimeError(fault)
        return sample

    # Once the return envelope has been set, a later replan may only narrow it.
    lo, hi = settings.workspace_min - .05, settings.workspace_max + .05
    radius = settings.workspace_radius + .05

    def stationary_pose(gap_started=None):
        # Hold the SDK command while the actual arm decelerates. Only distinct
        # feedback samples acquired after hold can establish a stationary window.
        held = time.monotonic()
        sample_hz = getattr(context.feedback_sampler, 'hz', 100.)
        max_sample_gap = max(.06, 1.5 / max(1., sample_hz))
        anchor = None
        anchor_time = held
        last_stamp = held
        while True:
            if cancelled():
                raise InterruptedError('已取消返回 HOME')
            now = time.monotonic()
            if gap_started is not None and now - gap_started >= .150:
                raise RuntimeError('停稳时保持 150 ms 后仍无新反馈')
            if now - held > 1.2:
                raise RuntimeError('等待指令与实测关节停稳超时')
            try:
                sample = feedback()
            except CachedFeedbackGap:
                # The arm is already holding. Restart the stationary window,
                # without spending a retry reserved for an interrupted move.
                if gap_started is None:
                    gap_started = now
                    print(f'[边界] {reason}，原地等待新的六轴反馈', flush=True)
                anchor = None
                context.stop_ctrl.wait(.010)
                continue
            if gap_started is not None:
                if sample['time'] <= gap_started:
                    context.stop_ctrl.wait(.010)
                    continue
                gap_started = None
            start = robot.get_command_pos()
            actual = sample['actual']
            initial = np.stack([position(start), position(actual)])
            for p, source in zip(initial, ('停稳指令', '停稳反馈')):
                check_return_position(p, lo, hi, radius, source)
            stamp = sample['time']
            if stamp > last_stamp:
                pair = np.stack([start, actual])
                if (anchor is None or stamp - last_stamp > max_sample_gap
                        or np.max(np.abs(pair - anchor)) > np.deg2rad(.35)):
                    anchor, anchor_time = pair, stamp
                elif stamp - anchor_time >= .15:
                    return start, actual, initial
                last_stamp = stamp
            context.stop_ctrl.wait(.01)

    def check_path(start, actual, goal):
        # The SDK applies one common quintic progress fraction to all six axes.
        yielded_at = time.monotonic()
        for origin, source in ((start, '指令预检'), (actual, '反馈预检')):
            steps = max(1, math.ceil(np.max(np.abs(goal - origin)) / np.deg2rad(.5)))
            for q in np.linspace(origin, goal, steps + 1):
                if cancelled():
                    raise InterruptedError('已取消返回 HOME')
                check_return_position(position(q), lo, hi, radius, source)
                if time.monotonic() - yielded_at >= .004:
                    time.sleep(0)  # Let the feedback and MIT threads run during long FK sweeps.
                    yielded_at = time.monotonic()

    def move_from_rest():
        nonlocal lo, hi, radius
        goal = context.home_joint_pos
        if (not np.isfinite(goal).all() or np.any(goal < robot.q_min)
                or np.any(goal > robot.q_max) or context.near_limit_home):
            raise ValueError('所选 HOME 不在普通关节返回范围内')
        start, actual, initial = stationary_pose()
        # Allow the small overshoot already present at a soft wall, bounded by
        # the same hard envelope used in follow mode. Never lower the table floor.
        lo = np.maximum(lo,
                        np.minimum(settings.workspace_min, initial.min(axis=0)) - .003)
        hi = np.minimum(hi,
                        np.maximum(settings.workspace_max, initial.max(axis=0)) + .003)
        radius = min(radius,
                     max(settings.workspace_radius, *np.linalg.norm(initial[:, :2], axis=1)) + .003)

        def checked_actual_joints():
            joints = feedback()['actual']
            check_return_position(position(joints), lo, hi, radius, '实测')
            return joints

        def guard():
            if cancelled():
                return True
            checked_actual_joints()
            check_return_position(position(robot.get_command_pos()), lo, hi, radius, '指令')
            return False

        for attempt in range(3):
            check_path(start, actual, goal)
            if cancelled():
                raise InterruptedError('已取消返回 HOME')
            try:
                current_actual = feedback()['actual']
                current_command = robot.get_command_pos()
            except CachedFeedbackGap:
                print('[边界] 路径预检后反馈短断，原地重新确认停稳', flush=True)
                current_command, current_actual, _ = stationary_pose(gap_started=time.monotonic())
            for current, source in ((current_actual, '实测'), (current_command, '指令')):
                check_return_position(position(current), lo, hi, radius, source)
            drift = np.max(np.abs(np.stack([current_actual - actual, current_command - start])))
            if drift <= np.deg2rad(.35):
                break
            if attempt == 2:
                raise RuntimeError('路径预检期间起点反复变化，保持暂停')
            start, actual, _ = stationary_pose()
        print(f'[边界] {reason}，正在返回本次 HOME', flush=True)
        with context.lock:
            context.control_status['error'] = f'{reason}，正在返回 HOME'
        if context.phase_telemetry:
            context.phase_telemetry.set_phase('home')
        robot.move_to_joints(goal, speed_deg_s=context.boundary_home_speed,
                             synchronized_home=True, cancel_requested=guard,
                             read_actual_joints=(checked_actual_joints
                                                 if getattr(context.feedback_sampler, 'cached', False) else None),
                             actual_tolerance_deg=[2., 2., context.home_j34_tolerance,
                                                   context.home_j34_tolerance, 2., 2.],
                             require_exact_target=True, raise_on_timeout=True)
        if guard():
            raise InterruptedError('已取消返回 HOME')

    arrived = False
    try:
        robot.hold()
        for attempt in range(3):
            try:
                move_from_rest()
                break
            except CachedFeedbackGap as gap:
                if cancelled():
                    raise InterruptedError('已取消返回 HOME')
                robot.hold()  # Replace the SDK trajectory before waiting for feedback.
                held = time.monotonic()
                if attempt == 2:
                    raise RuntimeError(f'回程反馈重复中断，保持暂停（{gap}）') from gap
                message = f'回程反馈中断，已保持位置（{gap}）'
                print(f'[边界] {message}', flush=True)
                with context.lock:
                    context.control_status['error'] = message
                while True:
                    if cancelled():
                        raise InterruptedError('已取消返回 HOME')
                    now = time.monotonic()
                    if now - held >= .150:
                        raise RuntimeError(f'保持 150 ms 后仍无新反馈（{gap}）') from gap
                    try:
                        sample = feedback()
                    except CachedFeedbackGap:
                        sample = None
                    if sample and held < sample['time'] and time.monotonic() - held < .150:
                        break
                    context.stop_ctrl.wait(.010)
                message = f'新反馈已恢复，保持 {(time.monotonic()-held)*1000:.0f} ms，重新确认停稳和回程'
                print(f'[边界] {message}', flush=True)
                with context.lock:
                    context.control_status['error'] = message
        arrived = True
        result = '已返回 HOME，张开手掌 1 秒或按 R 再次跟随'
    except Exception as exc:
        result = f'边界返回 HOME 已暂停：{exc}'
    finally:
        try:
            if not robot.is_stopping():
                robot.hold()
        except Exception:
            arrived = False
            raise
        finally:
            if context.phase_telemetry:
                context.phase_telemetry.set_phase(None)
            with context.lock:
                interrupted = cancelled()  # Discard requests queued while returning.
                control.returning_home = False
                control.following = False
                control.gesture_start_allowed = arrived and not interrupted
                if control.gesture_start_allowed:
                    control.boundary_arrived_at = time.monotonic()
                elif arrived:
                    result = '返回 HOME 后已暂停'
    with context.lock:
        context.control_status['error'] = result
    print(f'[边界] {result}', flush=True)
