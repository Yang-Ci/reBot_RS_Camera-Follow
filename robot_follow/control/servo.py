"""Visual-servo worker. Hardware and runtime dependencies are supplied explicitly."""

from __future__ import annotations

import math
import time
from contextlib import nullcontext
from dataclasses import dataclass, fields
from queue import SimpleQueue
from threading import Event
from typing import TYPE_CHECKING, Any, Callable

import numpy as np

from robot_follow.control.boundary_home import (constrain_joint_velocity, project_velocity,
                                                return_at_boundary, workspace_limits)
from robot_follow.control.feedback import near_limit_feedback_error, feedback_corrected_joints
from robot_follow.control.depth_recovery import DepthTargetRecovery
from robot_follow.control.hand_rings import (HandRings, MAX_GAP_S, smooth_chase,
                                             wrist_orientation_weight)
from robot_follow.control.planar import PlanarFollower
from robot_follow.control.trajectory import JointTrajectory, limit_norm
from robot_follow.perception.palm_stabilizer import PalmStabilizer
from robot_follow.control.table_safety import (SLOWDOWN_HEIGHT_M, TABLE_HOME_HEIGHT_M,
                                               feedback_error, limit_downward_velocity,
                                               trajectory_downward_cap)
from robot_follow.control.state import ServoState
from robot_follow.control.j5 import J5Fault, J5TrackingGuard
from robot_follow.runtime.observation import TargetObservation
from robot_follow.runtime.control import EMPTY_RETURN_S, RunControl
from robot_follow.runtime.telemetry import LiveTelemetryPublisher, gripper_command_fields
from robot_follow.hardware.interfaces import RobotControl
from robot_follow.control.target_filter import BearingDepthEKF, KalmanTarget3D
from robot_follow.control.palm_continuity import PalmContinuity
from robot_follow.control.palm_stop import PalmStopObserver
from robot_follow.control.kinematics import (compute_damped_pseudoinverse, compute_manipulability,
    compute_orientation_error, camera_velocity_to_tcp)
from robot_follow.runtime.diagnostics import J5_FIELDS, feedback_age_ms
from robot_follow.control.timing import (scaled_decay, compensate_palm_velocity, measurement_age,
    dynamic_lead_seconds, camera_point_to_world, world_point_to_camera,
    adaptive_feedforward_scale, scaled_alpha, horizontal_radial_soft_wall,
    camera_twist_from_tcp, AxisProcessNoiseGate, FastStartGate, SlowFollowGate,
    AdaptiveLeadGate, LateralMotion, OpticalFlowSpeedLimit, PalmDecelerationBrake, StaticVelocityHold)

if TYPE_CHECKING:
    from robot_follow.runtime.diagnostics import ActualFeedbackSampler, DiagnosticRecorder


@dataclass
class ServoContext:
    """Services and mutable state used by a single servo worker."""
    stop_ctrl: Event
    web_control: bool
    web_commands: SimpleQueue
    lock: Any
    control: RunControl
    follow_enabled: bool
    robot: RobotControl
    servo_state: ServoState
    observation: TargetObservation
    near_limit_home: bool
    feedback_sampler: ActualFeedbackSampler | None
    home_joint_pos: np.ndarray
    control_status: dict[str, Any]
    axis_q_gate: AxisProcessNoiseGate
    kf: KalmanTarget3D
    fast_start: FastStartGate
    slow_follow: SlowFollowGate
    desired_depth: float
    lead_gate: AdaptiveLeadGate
    t_tcp_camera: np.ndarray
    lambda_gain_xyz: np.ndarray
    desired_rotation: np.ndarray
    max_vel_cart: float
    static_vel_hold: StaticVelocityHold
    stationary_joint_hold: bool
    stationary_joint_hold_active: list[bool]
    diag_recorder: DiagnosticRecorder | None
    live_publisher: LiveTelemetryPublisher | None
    feedback_hz: float
    compute_tcp_fk_and_jacobian: Callable[..., Any]
    pause_outside_workspace: Callable[..., Any]
    apply_stationary_joint_hold: Callable[..., Any]
    table_safety_enabled: bool = False
    owner_gripper: Any = None
    gripper_move_threshold: float = 0.
    gripper_bounds: tuple = (None, None)
    allow_new_palm_position: bool = False
    confirm_palm_return: bool = False
    smooth_trajectory: bool = False
    wrist_rings: HandRings | None = None
    planar: PlanarFollower | None = None
    gesture_gripper: Any = None
    stabilize_palm: bool = False
    palm_stop_transport_s: float = 0.
    boundary_home_speed: float = 0.
    phase_telemetry: Any = None


@dataclass(frozen=True)
class ServoSettings:
    """Validated control values captured when the worker starts."""
    ctrl_rate: float
    target_stale_s: float
    kf_enable: bool
    kf_axis_adapt_enable: bool
    kf_static_q_scale: float
    kf_adapt_decay: float
    kf_resync_frames: int
    kf_axis_adapt_static_guard: bool
    kf_adapt_enable: bool
    kf_adapt_ref: float
    kf_adapt_max: float
    ff_kf_deadband_off: float
    ff_kf_deadband_on: float
    kf_ff_exit_frames: int
    ff_max_vel: float
    coast_max_vel: float
    coast_frames: int
    reach_soft_start: float
    coast_decay: float
    kf_dynamic_lead: bool
    kf_lead_ms: float
    kf_lead_max_ms: float
    kf_lead_adaptive: bool
    lost_hold_frames: int
    workspace_min: np.ndarray
    workspace_max: np.ndarray
    workspace_radius: float
    kf_slow_follow_enable: bool
    kf_slow_follow_release: float
    kf_slow_follow_speed: float
    position_deadband: float
    deadband_hysteresis: float
    servo_direction: float
    ff_taper_dist: float
    vel_feedforward: float
    ff_smooth: float
    ff_min_speed: float
    ff_adaptive_taper_enable: bool
    ff_taper_speed_ref: float
    ff_taper_max_dist: float
    reach_dock_dist: float
    reach_min_scale: float
    reach_soft_end: float
    reach_att_tau: float
    orientation_deadband: float
    k_orientation: float
    max_vel_angular: float
    reversal_fast_response: bool
    reversal_residual_scale: float
    smooth_alpha: float
    max_accel: float
    reversal_accel_boost: float
    static_vel_hold_enable: bool
    damping_adaptive: bool
    manipulability_threshold: float
    damping_base: float
    min_manipulability_speed_scale: float
    max_vel_joint: float

    @classmethod
    def from_configuration(cls, config):
        """Capture the validated follow settings used by one worker."""
        values = {item.name: getattr(config, item.name) for item in fields(cls)}
        # Arrays are copied so later configuration changes cannot move the walls.
        for key in ('workspace_min', 'workspace_max'):
            values[key] = np.array(values[key], copy=True)
        return cls(**values)


def run_servo_loop(context: ServoContext, settings: ServoSettings):
    """Keep a fatal control failure visible until the operator shuts down."""
    try:
        _run_servo_loop(context, settings)
    except Exception as exc:
        reason = f'伺服异常，已暂停: {exc}'
        with context.lock:
            context.control.following = False
            context.control.gesture_start_allowed = False
            context.control.servo_failed = True
            context.control_status.update(active=False, joint_speed=0.0, error=reason)
        try:
            context.robot.hold()
        except Exception as hold_error:
            reason += f'；保持失败，请使用硬件急停: {hold_error}'
            with context.lock:
                context.control_status['error'] = reason
        print(f'\n[安全] {reason}', flush=True)
        # Do not silently restart or initiate an unverified return path. Keep
        # reporting the fault until the operator requests shutdown.
        while not context.stop_ctrl.is_set():
            if context.live_publisher is not None:
                context.live_publisher.offer({
                    'host_time': time.monotonic(), 'following': 0, 'visible': 0,
                    'hold_latch': 0, 'fb_valid': 0, 'q_cmd_valid': 0,
                    'servo_failed': 1, 'error': reason})
            context.stop_ctrl.wait(.5)


def _wrist_target(palm, other, ambiguous):
    """The wrist tracker can associate one owner even when another hand is visible."""
    return (palm is not None and palm.visual_track is not None and not ambiguous
            and ((palm.solo and other is None) or palm.matched_owner))


def _wrist_hold_reason(fields, *, visible, bridged, multiple):
    """Report what interrupted the current frame, even without a valid depth."""
    count = fields.get('detected_hands')
    if not visible and ((count is not None and count > 1) or (count is None and multiple)):
        return '暂时无法确认目标手，保持位置'
    if fields.get('hand_mode') == 'selecting':
        return (fields.get('depth_status') or '等待确认目标') + '，保持位置'
    if not visible or bridged:
        return '手掌丢失，保持位置'
    return '等待目标手的有效深度，保持位置'


def _check_empty_scene(context, waiting_for_feedback):
    """Caller holds the publication lock, after the servo and pause checks."""
    control = context.control
    if waiting_for_feedback or context.observation.visible or not context.follow_enabled:
        control.clear_empty_scene()
        return
    remaining = control.empty_remaining(time.monotonic())
    if remaining is None or not context.web_commands.empty():
        return
    if remaining > 0.:
        context.control_status['error'] = f'手掌丢失，{max(.1, remaining):.1f} 秒后自动回零，空格暂停可取消'
        return
    # Use the same single shutdown path as Q/Esc. Only RuntimeResources
    # may initiate the return, after the servo and feedback reader stop.
    control.following = control.gesture_start_allowed = False
    control.quit_requested.set()
    context.control_status.update(active=False, error='连续未检测到手，正在自动回零失能')
    print(f'[自动回零] 连续 {EMPTY_RETURN_S:g} 秒未检测到手，结束跟随并回零失能', flush=True)


def _run_servo_loop(context: ServoContext, settings: ServoSettings):
    next_deadline = time.monotonic()
    last_loop_time = None
    _zero3 = np.zeros(3)
    target_desired = np.array([0.0, 0.0, context.desired_depth])
    last_cached_stamp = None
    j5_guard = J5TrackingGuard()
    reset_after_home = False
    trajectory = JointTrajectory(acceleration_rise_s=.015) if context.smooth_trajectory else None
    rings = context.wrist_rings
    wrist_max_age = min(MAX_GAP_S, settings.target_stale_s)
    high_speed = rings.high_speed_weight(context.max_vel_cart) if rings is not None else 0.
    last_chase = 0.
    palm_filter = (PalmStabilizer(median_of_three=not context.smooth_trajectory)
                   if context.stabilize_palm else None)
    # The rings already brake on distance to the centre. Multiplying by
    # speed / recent peak as well causes a dip and rebound on every slow turn.
    palm_brake = PalmDecelerationBrake() if context.stabilize_palm and rings is None else None
    # Profile EMA/decay coefficients and legacy tick counts are specified at
    # 100 Hz. New camera-frame confirmation counts remain independent of this.
    motion_ticks = max(1, round(settings.kf_ff_exit_frames * .010 / settings.ctrl_rate))
    settle_ticks = max(1, round(.080 / settings.ctrl_rate))
    # Wrist rings hold on every optical-flow frame, so there is no flow
    # velocity to throttle when a measured wrist target returns.
    flow_limit = OpticalFlowSpeedLimit() if context.stabilize_palm and rings is None else None
    depth_recovery = DepthTargetRecovery(target_desired, allow_new_position=context.allow_new_palm_position,
                                         require_single_track=context.confirm_palm_return)
    continuity = (PalmContinuity()
                  if settings.kf_enable and isinstance(context.kf, BearingDepthEKF) else None)
    lateral = LateralMotion()
    # Wrist motion compensation still drives feed-forward and slow sweeps
    # when stationary joint holding is disabled.
    stop_observer = (PalmStopObserver() if continuity is not None and context.table_safety_enabled
                     and context.t_tcp_camera is not None else None)
    solo_positioning = False
    last_pinch_sequence = 0
    was_following = False
    wrist_started_at = 0.
    discarded_step = None
    while not context.stop_ctrl.is_set() and not context.control.quit_requested.is_set():
        pause_requested = False
        while not context.web_commands.empty():
            requested = context.web_commands.get_nowait()
            # If multiple signals arrive in one tick, pause always wins.
            if pause_requested:
                continue
            pause_requested = requested is False
            with context.lock:
                if requested == 'gesture':
                    if context.control.gesture_start_allowed and context.follow_enabled:
                        context.control.following = True
                        context.control.gesture_start_allowed = False
                else:
                    context.control.following = bool(requested) and context.follow_enabled
                    context.control.gesture_start_allowed = False
                    if pause_requested:
                        context.control.clear_empty_scene()
                        if not context.control_status.get('error') or '秒后自动回零' in context.control_status['error']:
                            context.control_status['error'] = '手动暂停，按 R 或点击开始跟随恢复'
        if context.robot.is_stopping():
            with context.lock:
                context.control.following = False
                context.control.quit_requested.set()
            print('[安全] 控制器正在停机，退出跟随', flush=True)
            break
        next_deadline += settings.ctrl_rate
        t0 = time.monotonic()
        dt = (settings.ctrl_rate if last_loop_time is None else
              float(np.clip(t0 - last_loop_time, 1e-3, 0.06)))
        last_loop_time = t0
        # A replacement frame gets the discarded step's time budget once.
        # Don't let a stalled loop catch up with a large acceleration jump.
        retrying = discarded_step is not None
        cycle_start, previous_dt = discarded_step if retrying else (t0, 0.)
        discarded_step = None
        cycle_dt = dt + previous_dt
        motion_dt = min(cycle_dt, 3 * settings.ctrl_rate) if rings is not None else dt
        q_cmd_log = None
        qd_cmd_log = None
        trajectory_height_log = orientation_log = ""
        context.servo_state.static_hold_now = False
        compensated_speed_log = None

        with context.lock:
            following = context.control.following and not reset_after_home
            reset_after_home = False
            frame_fields = context.observation.frame_fields
            planar_sample = context.observation.planar_sample
            target_cam = (None if context.observation.position_cam is None
                          else np.array(context.observation.position_cam, dtype=np.float64))
            observed_target = target_cam
            pinch_sequence = context.observation.pinch_sequence
            pinch_sample = context.observation.pinch_sample
            ambiguous_palms = context.observation.ambiguous_palms
            ambiguous_at = context.observation.ambiguous_at
            measured_point = context.observation.measured_point
            depth_window = context.observation.depth_window if rings is not None else ()
            measured_palm = context.observation.measured_palm
            other_palm = context.observation.other_palm
            frozen_meas = context.observation.frozen
            bridged = context.observation.bridged
            visible = context.observation.visible
            obs_seq = context.observation.sequence
            obs_time = context.observation.observed_at
            arrival_time = context.observation.arrived_at
            pub_time = context.observation.published_at
            hw_time_used = context.observation.hardware_time
            processing_ms = context.observation.processing_ms

        if following and context.near_limit_home:
            snapshot = context.feedback_sampler.snapshot() if context.feedback_sampler is not None else None
            fault = near_limit_feedback_error(snapshot, t0, context.home_joint_pos[1], context.robot.q_min[1])
            if fault:
                with context.lock:
                    context.control.following = False
                    context.control_status['error'] = fault + '，跟随已暂停'
                print(f'\n[安全] {fault}，跟随已暂停', flush=True)
                following = False

        # 控制侧独立看门狗：即使视觉线程卡在检测/后处理，也不能让
        # visible 永久停留在 True。保留最后目标供原有有界 coast 使用。
        stale_observation = visible and obs_time > 0.0 and t0 - obs_time > settings.target_stale_s
        if stale_observation:
            visible = False

        # Keep the original observation-loss/coasting behavior while still
        # requiring fresh actual-joint feedback for tabletop protection.
        table_feedback = None
        feedback_tcp = None
        waiting_for_feedback = False
        if not following:
            last_chase = 0.
            if trajectory is not None:
                trajectory.reset()
            j5_guard.reset()
            last_cached_stamp = None
        if following and context.table_safety_enabled:
            table_feedback = (context.feedback_sampler.snapshot()
                              if context.feedback_sampler is not None else None)
            now = time.monotonic()
            reason = feedback_error(table_feedback, now, j5_guard=j5_guard)
            if (table_feedback is None and last_cached_stamp is not None
                    and 0 <= now - last_cached_stamp < .100):
                waiting_for_feedback = True
                reason = ''
            elif not reason and table_feedback.get('source') == 'cache':
                last_cached_stamp = table_feedback['time']
            if (not reason and target_cam is not None and
                    (target_cam.shape != (3,) or not np.all(np.isfinite(target_cam)))):
                reason = '手掌目标无效，已暂停'
            # Record feedback even on a missed frame. The next exposure
            # may have occurred while the command loop was holding.
            if not reason and not waiting_for_feedback and stop_observer is not None:
                try:
                    feedback_tcp, rotation, _ = context.compute_tcp_fk_and_jacobian(
                        context.robot, table_feedback['actual'])
                    stop_observer.record_pose(table_feedback['time'], feedback_tcp, rotation,
                                              context.t_tcp_camera)
                except Exception as exc:
                    reason = f'反馈位姿计算失败，已暂停: {exc}'
            if reason:
                with context.lock:
                    context.control.following = False
                    context.control.gesture_start_allowed = False
                    context.control_status['error'] = reason
                    context.control_status['active'] = False
                print(f'\n[安全] {reason}', flush=True)
                following = False

        if was_following and not following and context.gesture_gripper is not None:
            _freeze_gripper(context.robot, context.gesture_gripper)
        just_started = following and not was_following
        if just_started or waiting_for_feedback:
            wrist_started_at = t0
        was_following = following
        if context.planar is not None:
            retry = _planar_tick(context, settings, t0, cycle_dt, following, just_started, table_feedback,
                                 waiting_for_feedback, planar_sample, visible, obs_seq, obs_time, frame_fields,
                                 can_retry=not retrying, cycle_start=cycle_start)
            if retry:
                discarded_step = (t0, dt)
                next_deadline = max(t0, next_deadline - settings.ctrl_rate)
                continue
            next_deadline = _wait_cycle(context, next_deadline)
            continue

        rejected = False
        fresh = (following and visible and target_cam is not None
                 and not (bridged or frozen_meas or waiting_for_feedback))
        if continuity is not None:
            if following:
                raw = np.asarray(measured_point) if measured_point is not None else observed_target
                velocity = context.kf.velocity()
                predicted = None
                if context.kf.initialized:
                    dt_obs = np.clip(obs_time - context.servo_state.kf_time, 0., .08)
                    predicted = context.kf.position() + velocity * dt_obs
                rejected = not continuity.observe(
                    raw, measured_palm, other_palm, obs_seq, ambiguous_at or obs_time, velocity,
                    predicted=predicted, fresh=fresh, ambiguous_palms=ambiguous_palms,
                    flow=bridged and visible and not frozen_meas and not waiting_for_feedback,
                    stale=stale_observation and not waiting_for_feedback)
                continuity.expire_blocked(t0, settings.lost_hold_frames * settings.ctrl_rate)
                if continuity.resumed or continuity.solo_acquired:
                    context.servo_state.reset()
                    context.kf.reset()
                    context.fast_start.reset()
                    context.slow_follow.reset()
                    context.axis_q_gate.reset()
                    if continuity.solo_acquired:
                        # Do not steer towards the previous palm or carry its
                        # velocity, stop latch or pinch samples into this track.
                        context.lead_gate.reset()
                        context.static_vel_hold.reset()
                        lateral.reset()
                        if stop_observer is not None:
                            stop_observer.clear()
                        if palm_filter is not None:
                            palm_filter.reset()
                            if palm_brake is not None:
                                palm_brake.reset()
                            if flow_limit is not None:
                                flow_limit.reset()
                        if context.owner_gripper is not None:
                            with context.lock:
                                context.owner_gripper.clear_observation()
                        depth_recovery.reset()
                        if continuity.resumed:
                            # Ramp the gain from the first tick at the new palm.
                            depth_recovery.start_release(raw, t0, first_step_s=settings.ctrl_rate)
                        solo_positioning = True
                    else:
                        anchor = (target_desired if settings.reversal_fast_response and continuity.return_moving
                                  else depth_recovery.last_target)
                        depth_recovery.reset()
                        depth_recovery.start_release(anchor, t0)
                    target_cam = raw.copy()
                if rejected:
                    target_cam = continuity.reference.copy() if continuity.reference is not None else None
            else:
                continuity.reset()
            recovery_palm = continuity.recovery_palm
            with context.lock:
                context.observation.recovery_palm = recovery_palm
                context.observation.recovery_rival = continuity.rival_track
        identity_hold = continuity is not None and continuity.holding
        if rings is not None:
            selected = _wrist_target(measured_palm, other_palm, ambiguous_palms)
        else:
            selected = (measured_palm is not None and measured_palm.solo
                        and other_palm is None and not ambiguous_palms)
        target_measured = fresh and not rejected and not identity_hold and selected

        recovery_weight = 1.0
        if following and not rejected:
            was_holding = depth_recovery.holding
            waiting_for_frame = stale_observation and 0.0 <= t0 - pub_time <= settings.target_stale_s
            recovery_weight = depth_recovery.update(
                target_cam, visible, frozen_meas, obs_seq, t0,
                bridged=bridged, waiting_for_frame=waiting_for_frame,
                track=(measured_palm.visual_track if context.confirm_palm_return and target_measured
                       and (rings is not None or measured_palm.uncontested) else None),
                point=measured_point, stamp=obs_time,
                first_step_s=settings.ctrl_rate if target_measured else 0.)
            if depth_recovery.holding and not was_holding:
                # The next accepted position starts a new track with zero velocity.
                context.kf.reset()
                context.servo_state.kf_last_seq = -1
                context.servo_state.kf_reject_count = 0
                context.servo_state.ff_moving = False
                context.servo_state.ff_exit_count = 0
                context.servo_state.slow_palm_seq = None
                context.servo_state.hold_latch = None
                context.servo_state.hold_world = None
                context.servo_state.target_vel_f[:] = 0.0
                context.fast_start.reset()
                context.slow_follow.reset()
            if depth_recovery.holding:
                # Keep running pose/feedback protection even if the hand disappears.
                target_cam = target_desired.copy()
        elif not following:
            depth_recovery.reset()

        if not visible:
            context.servo_state.lost_counter += 1
        else:
            context.servo_state.lost_counter = 0

        # A single, measured hand always drives position feedback. Speed
        # confidence only controls prediction, never the position error.
        target_follow = target_measured and not depth_recovery.holding
        reliable_xy = (settings.reversal_fast_response and continuity is not None and target_follow
                       and recovery_weight >= 1. and measured_point is not None
                       and measured_palm.uncontested and measured_palm.visual_track is not None)
        if reliable_xy:
            lateral.update(measured_point, measured_palm, obs_seq, obs_time, target_cam[2])
        else:
            lateral.reset()
        palm_stopped = False
        if stop_observer is not None:
            if reliable_xy:
                stop_observer.update(measured_point, measured_palm.visual_track, obs_seq,
                                     obs_time, context.servo_state.ff_moving,
                                     pose_delay_s=0. if hw_time_used else context.palm_stop_transport_s)
                palm_stopped = stop_observer.anchor is not None
            elif (following and not (waiting_for_feedback or rejected or identity_hold or depth_recovery.holding)
                  and (not visible or bridged or frozen_meas) and stop_observer.recent(t0)):
                # A late servo tick has no new evidence. Keep the measured
                # positions, but require two fresh observations to resume.
                # An actual missing or estimated frame breaks the trajectory.
                stop_observer.reset_trend(keep_samples=stale_observation
                                          and obs_seq == stop_observer.sequence
                                          and not (bridged or frozen_meas))
                palm_stopped = stop_observer.anchor is not None
            else:
                stop_observer.clear(poses=not following)
        moving_xy = (reliable_xy and stop_observer is not None and not palm_stopped
                     and stop_observer.sequence == obs_seq and stop_observer.moving_xy)
        palm_input = None
        if palm_filter is not None:
            if (following and not rejected and visible and target_cam is not None and not frozen_meas and not bridged
                    and not depth_recovery.holding and not waiting_for_feedback):
                target_cam = palm_input = palm_filter.update(target_cam, obs_seq, obs_time)
            else:
                palm_filter.reset()

        # ── 时间戳卡尔曼：状态保存在最近观测时刻 ─────────────────
        # 新观测按真实观测间隔 update；重复控制周期不再反复修改后验状态。
        # 使用时再按 now-kf_time 外推到现在，避免异步观测的时间错位。
        new_kf_meas = bool(not rejected and visible and target_cam is not None and not depth_recovery.holding
                           and not frozen_meas and obs_seq != context.servo_state.kf_last_seq)
        lead_s = 0.0
        lateral_weight = 0.
        image_xy_active = False
        if settings.kf_enable:
            context.servo_state.kf_rejected_now = rejected
            if not visible or frozen_meas:
                context.servo_state.slow_active = False
            if settings.kf_axis_adapt_enable:
                if not visible or frozen_meas:
                    context.axis_q_gate.reset()
                else:
                    context.axis_q_gate.relax(dt)
                context.kf.q_scale = context.axis_q_gate.scales.copy()
                if not context.servo_state.ff_moving and settings.kf_static_q_scale < 1.0:
                    context.kf.q_scale = np.full(3, settings.kf_static_q_scale)
            else:
                context.kf.q_scale = max(1.0, context.kf.q_scale * scaled_decay(
                    settings.kf_adapt_decay, dt))
            if new_kf_meas:
                meas_time = obs_time if obs_time > 0.0 else t0
                if context.kf.initialized:
                    # 异常/乱序时间戳不允许滤波器时间倒退。
                    meas_time = max(meas_time, context.servo_state.kf_time + 1e-3)
                if not context.kf.initialized:
                    context.kf.update(target_cam, 0.0)
                    context.servo_state.kf_time = meas_time
                    context.servo_state.kf_last_seq = obs_seq
                    context.servo_state.kf_reject_count = 0
                else:
                    dt_meas = float(np.clip(meas_time - context.servo_state.kf_time, 1e-3, 0.50))
                    predicted = context.kf.position() + context.kf.velocity() * dt_meas
                    measurement = palm_input if palm_input is not None else observed_target
                    innov = float(np.linalg.norm(measurement - predicted))
                    gate = (0.06 + 2.0 * float(np.linalg.norm(context.kf.velocity()))
                            * dt_meas)
                    if continuity is None and innov > gate:
                        target_cam = measurement
                        palm_input = None
                        if settings.kf_axis_adapt_enable:
                            context.axis_q_gate.reset()
                            context.kf.q_scale = context.axis_q_gate.scales.copy()
                        context.servo_state.kf_reject_count += 1
                        context.servo_state.kf_rejected_now = True
                        if context.servo_state.kf_reject_count >= settings.kf_resync_frames:
                            context.kf.reset()
                            context.kf.update(target_cam, 0.0)
                            context.servo_state.kf_time = meas_time
                            context.servo_state.kf_reject_count = 0
                            context.servo_state.hold_latch = None
                            context.servo_state.hold_world = None
                            context.fast_start.reset()
                            context.slow_follow.reset()
                            context.servo_state.slow_active = False
                            with context.lock:
                                context.control_status["error"] = "KF重同步"
                        else:
                            context.kf.predict(dt_meas)
                            context.servo_state.kf_time = meas_time
                    else:
                        if settings.kf_axis_adapt_enable:
                            # v9 会先放大 Q、随后才复位，静止噪声可能因此被
                            # 放大并误解锁。静止观测直接用基准 Q；运动确认后
                            # 原分轴加速增强不变，false 可独立复现 v9 顺序。
                            q_valid = (context.servo_state.ff_moving
                                       or not settings.kf_axis_adapt_static_guard)
                            context.kf.q_scale = context.axis_q_gate.update(
                                target_cam - predicted, dt, valid=q_valid)
                        elif settings.kf_adapt_enable:
                            context.kf.q_scale = float(np.clip(
                                innov / settings.kf_adapt_ref, 1.0, settings.kf_adapt_max))
                        context.kf.update(target_cam, dt_meas)
                        context.servo_state.kf_time = meas_time
                        context.servo_state.kf_reject_count = 0
                    context.servo_state.kf_last_seq = obs_seq

            _kv_raw = context.kf.velocity() if context.kf.initialized else np.zeros(3)
            if frozen_meas:
                # Preserve lateral tracking, suppress stale depth velocity.
                _kv_raw[2] = 0.0
            # A rejected linear-KF sample stays rejected between camera frames.
            if context.servo_state.kf_reject_count and obs_seq == context.servo_state.kf_last_seq:
                context.servo_state.kf_rejected_now = True
                if target_cam is not None:
                    age = measurement_age(t0, context.servo_state.kf_time, max_age=.25) if visible else 0.
                    target_cam = context.kf.position() + _kv_raw * age
            target_follow = target_follow and not context.servo_state.kf_rejected_now
            lateral_position = context.kf.position()
            lateral_weight = lateral.blend(lateral_position, _kv_raw, context.servo_state.ff_moving,
                                            context.fast_start.origin, settings.ff_max_vel)
            # 相机装在手腕上：KF 看到的是“手掌相对相机”的速度，
            # 机械臂自身的运动也会让静止手掌在画面里移动。静止判定
            # 必须使用扣除相机自运动后的手掌速度，否则停手后会形成
            # “锁存→机械臂动→KF 看到假速度→解锁”的极限环。
            # 运动段 FF/lead 保持原相机系速度（实机验证过的稳定手感）；
            # 补偿速度只用于静止判定，避免自运动反馈进前馈/lead。
            _kv = compensate_palm_velocity(
                _kv_raw, context.servo_state.prev_camera_twist, context.kf.position()) \
                if context.kf.initialized else _kv_raw.copy()
            if frozen_meas:
                _kv[2] = 0.0
            _kvn = float(np.linalg.norm(_kv))
            compensated_speed_log = _kvn
            # A slow, coherent lateral sweep can stay below the usual stop
            # speed. The EKF innovation and the existing displacement gate
            # provide independent evidence that the hand is moving.
            stop_speed = settings.ff_kf_deadband_off
            if continuity is not None and not context.kf.lateral_quiet:
                stop_speed = min(stop_speed, .025)
            _was_moving = context.servo_state.ff_moving
            # A measured slow drag or three consistent return frames can
            # establish motion while the filtered velocity is still near zero.
            moving_return = (continuity is not None and continuity.return_moving
                             and settings.reversal_fast_response and recovery_weight < 1.
                             and fresh and not rejected and not identity_hold and not depth_recovery.holding)
            # Approach a newly acquired palm using position feedback only.
            # Camera motion can look like a moving hand during this approach.
            # A missed measurement suspends it until fresh depth is available.
            if solo_positioning:
                if not following or identity_hold or palm_stopped or moving_xy or moving_return:
                    solo_positioning = False
                elif fresh:
                    solo_positioning = (target_follow and np.linalg.norm(context.kf.position() - target_desired)
                                        > settings.position_deadband)
            if palm_stopped or solo_positioning:
                context.servo_state.ff_moving = False
                context.servo_state.ff_exit_count = 0
            elif (moving_xy or moving_return) and not context.servo_state.kf_rejected_now:
                context.servo_state.ff_moving = True
                context.servo_state.ff_exit_count = 0
                context.servo_state.slow_palm_seq = None
            elif context.servo_state.ff_moving:
                if context.servo_state.confirm_slow_palm(
                        _kvn < stop_speed, obs_seq, t0,
                        visible and not frozen_meas and not context.servo_state.kf_rejected_now):
                    context.servo_state.ff_moving = False
                    context.servo_state.ff_exit_count = 0
            elif (new_kf_meas and context.fast_start.enable and lateral_weight > 0.
                  and ((lateral_weight > .6 and np.linalg.norm(_kv[:2]) > settings.ff_kf_deadband_on)
                       or lateral.moving_along_sweep(_kv, settings.ff_kf_deadband_off))):
                context.servo_state.ff_moving = True
                context.servo_state.ff_exit_count = 0
            elif _kvn > settings.ff_kf_deadband_on:
                context.servo_state.ff_exit_count += 1
                if context.servo_state.ff_exit_count >= motion_ticks:
                    context.servo_state.ff_moving = True
                    context.servo_state.ff_exit_count = 0
            else:
                context.servo_state.ff_exit_count = 0

            # 机械臂已在死区内连续多周期零速，但 KF 残余速度仍把
            # ff_moving 拉在 True 时，强制进入静止。否则残余目标漂移
            # 会每隔几周期推一次关节，表现为上下“点动”。
            if (context.servo_state.ff_moving and context.servo_state.in_deadband and not moving_xy
                    and context.servo_state.last_joint_speed < 0.03):
                context.servo_state.settled_frames += 1
                if context.servo_state.settled_frames >= settle_ticks:
                    context.servo_state.ff_moving = False
                    context.servo_state.ff_exit_count = 0
                    context.servo_state.settled_frames = 0
            else:
                context.servo_state.settled_frames = 0

            # 静止确认后立即回到 v8 基准 Q，不让加速段倍率残留到停靠。
            if settings.kf_axis_adapt_enable and not context.servo_state.ff_moving:
                context.axis_q_gate.reset()
                context.kf.q_scale = (np.full(3, settings.kf_static_q_scale)
                              if settings.kf_static_q_scale < 1.0
                              else context.axis_q_gate.scales.copy())
            if not context.servo_state.ff_moving:
                context.servo_state.slow_palm_seq = None

            # 连续三维观测同向位移时提前恢复速度前馈。
            # 必须同时存在补偿后的真实手掌速度，避免纯相机自运动
            # 通过原始像素位移误触发快速通道。
            if (not palm_stopped and not solo_positioning and not context.servo_state.ff_moving
                    and new_kf_meas
                    and not context.servo_state.kf_rejected_now and _kvn > stop_speed
                    and context.fast_start.update(target_cam)):
                context.servo_state.ff_moving = True
                context.servo_state.hold_latch = None
                context.servo_state.ff_exit_count = 0
                context.fast_start.reset()
                with context.lock:
                    context.control_status["fast_start"] = True

            if context.servo_state.ff_moving != _was_moving:
                with context.lock:
                    context.control_status["ffm"] = context.servo_state.ff_moving

            # Track displacement independently of the stationary lock. The same
            # tracked palm may remain visible when another hand enters the frame.
            if context.servo_state.ff_moving or (target_follow and solo_positioning):
                context.fast_start.reset()
            elif context.kf.initialized and context.fast_start.origin is None:
                context.fast_start.reset(target_cam if target_cam is not None else context.kf.position())

            if context.servo_state.ff_moving or target_follow:
                context.servo_state.hold_latch = None
                context.servo_state.hold_world = None
                context.slow_follow.reset()
                context.servo_state.slow_active = False
            elif context.kf.initialized:
                if context.servo_state.hold_latch is None:
                    # hold_latch 是静止状态标记；世界系目标 hold_world
                    # 在控制线程拿到 FK 位姿后建立（见控制段）。
                    context.servo_state.hold_latch = context.kf.position().copy()
                    context.servo_state.hold_world = None
                    context.slow_follow.reset()
                    context.servo_state.slow_active = False
                elif context.servo_state.kf_rejected_now:
                    context.slow_follow.reset()
                    context.servo_state.slow_active = False
            # 静止判定用补偿速度；正常运动段的前馈仍沿用原相机系
            # KF 速度，保持已经实机验证过的巡航/高速手感不变。
            # 静止时 ff_moving=False 会把前馈整体归零，不会把自运动
            # 注入停手瞬间。
            context.servo_state.target_vel_f = (np.clip(_kv_raw, -settings.ff_max_vel, settings.ff_max_vel)
                               if (context.servo_state.ff_moving and context.servo_state.slow_palm_seq is None
                                   and not context.servo_state.kf_rejected_now) else np.zeros(3))

        brake_scale = 1.0
        if palm_brake is not None:
            if (not following or not visible or depth_recovery.holding
                    or compensated_speed_log is None or not context.servo_state.ff_moving):
                palm_brake.reset()
            elif palm_input is not None and not context.servo_state.kf_rejected_now:
                brake_scale = palm_brake.update(compensated_speed_log, obs_time,
                                                settings.ff_kf_deadband_on, settings.target_stale_s)
            elif palm_brake.stamp is not None and 0 <= t0 - palm_brake.stamp <= settings.target_stale_s:
                # Cached joint feedback can arrive a tick after the RGB frame.
                # Keep the last reduction until a fresh measurement is usable.
                brake_scale = palm_brake.scale
            else:
                palm_brake.reset()

        if flow_limit is not None:
            if not following:
                flow_limit.reset()
            elif visible and (bridged or (palm_input is not None and not context.servo_state.kf_rejected_now)):
                flow_limit.update(bridged, obs_time)
        flow_scale = flow_limit.scale if flow_limit is not None else 1.0

        # ── 丢失外推：全部按实际 dt 积分/衰减 ─────────────────────
        if visible:
            context.servo_state.coast_offset[:] = 0.0
            cv = context.servo_state.target_vel_f.copy()
            cvn = float(np.linalg.norm(cv))
            if cvn > settings.coast_max_vel:
                cv *= settings.coast_max_vel / cvn
            context.servo_state.coast_vel = cv
            context.servo_state.coast_err = float(np.linalg.norm(
                target_cam - np.array([0.0, 0.0, context.desired_depth]))) \
                if target_cam is not None else 1e9
        elif (target_cam is not None and 0 < context.servo_state.lost_counter <= settings.coast_frames
                and context.servo_state.coast_err < 0.15
                and not context.servo_state.near_wall and context.servo_state.reach_r_now <= settings.reach_soft_start):
            context.servo_state.coast_offset += context.servo_state.coast_vel * dt
            context.servo_state.coast_vel *= scaled_decay(settings.coast_decay, dt, settings.ctrl_rate)
        if target_cam is not None and context.servo_state.lost_counter > 0:
            target_cam = target_cam + context.servo_state.coast_offset

        # KF 位置先按观测年龄外推到现在；额外 lead 单独加权。
        # 年龄补偿始终保留；静止时只撤销额外 lead 和前馈。
        lead_raw_s = 0.0
        lead_error_now = 0.0
        kf_speed_now = (float(np.linalg.norm(_kv_raw))
                        if settings.kf_enable and context.kf.initialized else 0.0)
        context.servo_state.lead_weight_now = 0.0
        context.servo_state.lead_target_weight = 0.0
        if (not settings.kf_enable or not visible or frozen_meas
                or context.servo_state.kf_rejected_now):
            context.lead_gate.reset()
        if (settings.kf_enable and visible and context.kf.initialized
                and not context.servo_state.kf_rejected_now):
            if not frozen_meas:
                # 硬件成像时刻包含传输段；lead 的处理项只计算主机处理，
                # 传输延迟已经包含在 age_s 中，不能重复补偿。
                processing_s = max(0.0, pub_time - arrival_time)
                age_s = measurement_age(t0, context.servo_state.kf_time, max_age=0.25)
                # 年龄外推必须用原始相机系速度：静止手掌在机械臂运动时
                # 的视位置变化，正是“现在”应有的观测位置。
                now_target = lateral_position + _kv_raw * age_s
                lead_error_now = float(np.linalg.norm(
                    now_target - np.array([0.0, 0.0, context.desired_depth])))
                if (context.servo_state.hold_latch is not None or
                        (target_follow and (not context.servo_state.ff_moving
                                          or context.servo_state.slow_palm_seq is not None))):
                    # 单手减速时只撤销额外预测，保留实时位置纠偏。
                    context.lead_gate.reset()
                    lead_s = 0.0
                    target_cam = now_target
                else:
                    lead_raw_s = (dynamic_lead_seconds(
                        settings.kf_lead_ms, processing_s, settings.kf_lead_max_ms)
                        if settings.kf_dynamic_lead and settings.kf_lead_ms > 0.0
                        else settings.kf_lead_ms / 1000.0)
                    if settings.kf_lead_adaptive and lead_raw_s > 0.0:
                        context.servo_state.lead_weight_now, context.servo_state.lead_target_weight = context.lead_gate.update(
                            _kv_raw, now_target - np.array(
                                [0.0, 0.0, context.desired_depth]),
                            dt, context.servo_state.ff_moving, valid=True)
                    else:
                        context.lead_gate.reset()
                        # false 只用于复现旧控制逻辑；正常实机保持 true。
                        context.servo_state.lead_weight_now = (1.0 if lead_raw_s > 0.0 else 0.0)
                        context.servo_state.lead_target_weight = context.servo_state.lead_weight_now
                    lead_s = lead_raw_s * context.servo_state.lead_weight_now
                    target_cam = now_target + _kv_raw * lead_s

        # Only a measured target palm may confirm a new movement. In particular
        # repeated servo ticks, KF predictions and optical flow cannot vote.
        ring_valid = False
        ring_error = None
        chase = chase_target = 0.
        if rings is not None:
            now = time.monotonic()
            ring_valid = (target_follow and measured_point is not None and measured_point[2] > 0.
                          and np.isfinite(measured_point).all()
                          and 0 <= now - obs_time <= wrist_max_age)
            if ring_valid:
                ray = np.asarray(measured_point[:2]) / measured_point[2]
                # PalmIdentity stores both coordinates in image-width units.
                height = measured_palm.image_height
                frame_xy = (measured_palm.xy[0], measured_palm.xy[1] / height) if height else None
                # Use the existing depth window only for the fast-start vote.
                # Apply the full freshness limit to the oldest vote as well.
                if depth_window and depth_window[0][1] < max(wrist_started_at, now - wrist_max_age):
                    depth_window = ()
                rings.update(ray, measured_palm.visual_track, obs_seq, obs_time, frame_xy=frame_xy,
                             depth_window=depth_window)
            elif (following and (not visible or bridged) and not stale_observation
                  and not (waiting_for_feedback or identity_hold or depth_recovery.holding
                           or frozen_meas or ambiguous_palms or other_palm is not None
                           or context.servo_state.kf_rejected_now or frame_fields.get('hand_mode') == 'selecting')):
                rings.miss(now)
            else:
                rings.reset()

        if following and not waiting_for_feedback and target_cam is not None and (
                identity_hold or depth_recovery.holding or context.servo_state.lost_counter <= settings.lost_hold_frames):
            try:
                current_joints = context.robot.get_command_pos()
                q_cmd_log = current_joints.copy()
                kinematic_joints = (feedback_corrected_joints(current_joints, snapshot)
                                    if context.near_limit_home else current_joints)
                tcp_pos, tcp_rot, J_robot = context.compute_tcp_fk_and_jacobian(
                    context.robot, kinematic_joints)
                actual_tcp = tcp_pos
                if context.table_safety_enabled:
                    if feedback_tcp is None:
                        feedback_tcp, _, _ = context.compute_tcp_fk_and_jacobian(
                            context.robot, table_feedback['actual'])
                    actual_tcp = feedback_tcp
                    _, below_floor = limit_downward_velocity(0.0, tcp_pos[2], actual_tcp[2])
                    if below_floor:
                        with context.lock:
                            context.control.following = False
                            context.control.gesture_start_allowed = False
                            context.control_status['active'] = False
                            context.control_status['joint_speed'] = 0.0
                            context.control_status['error'] = '桌面安全边界触发，已暂停'
                        context.robot.hold()
                        print('\n[安全] 桌面安全边界触发，保持并暂停', flush=True)
                        continue
                with context.lock:
                    context.control_status["tcp"] = tcp_pos.round(3).tolist()

                tcp_radius = float(np.hypot(tcp_pos[0], tcp_pos[1]))
                # Check measured as well as commanded pose before allowing sliding.
                positions = (tcp_pos, actual_tcp) if context.boundary_home_speed > 0 else (tcp_pos,)
                outside = next((p for p in positions if not np.all(np.isfinite(p))
                                or np.any(p < settings.workspace_min - .05)
                                or np.any(p > settings.workspace_max + .05)
                                or np.hypot(p[0], p[1]) > settings.workspace_radius + .05), None)
                if outside is not None:
                    context.pause_outside_workspace(context.robot, context.lock, context.control,
                                                    context.control_status, outside)
                    continue

                # 有效单手使用实时掌心位置。其他路径仍可锁住世界系目标，
                # 并通过慢拖判断以受限速度迁移 hold_world。
                if (context.t_tcp_camera is not None and context.servo_state.hold_latch is not None):
                    if context.servo_state.hold_world is None:
                        world_hold = camera_point_to_world(
                            target_cam, tcp_pos, tcp_rot, context.t_tcp_camera)
                        if np.linalg.norm(world_hold) > 1e-6:
                            context.servo_state.hold_world = world_hold
                            context.slow_follow.reset(context.servo_state.hold_world)
                            context.servo_state.slow_active = False
                    if context.servo_state.hold_world is not None:
                        if (new_kf_meas and not frozen_meas
                                and not context.servo_state.kf_rejected_now):
                            world_obs = camera_point_to_world(
                                target_cam, tcp_pos, tcp_rot,
                                context.t_tcp_camera)
                            if np.linalg.norm(world_obs) > 1e-6:
                                context.servo_state.slow_active = context.slow_follow.update(
                                    world_obs,
                                    enabled=(settings.kf_slow_follow_enable
                                             and not context.servo_state.in_deadband))
                                delta = world_obs - context.servo_state.hold_world
                                distance = float(np.linalg.norm(delta))
                                if (context.servo_state.slow_active
                                        and distance > settings.kf_slow_follow_release):
                                    step = min(
                                        distance - settings.kf_slow_follow_release,
                                        settings.kf_slow_follow_speed * dt)
                                    context.servo_state.hold_world = (context.servo_state.hold_world
                                                     + delta / distance * step)
                                # 不再使用“偏离 hold_tol 就 0.06m/s 拉回”
                                # 的旧兜底：它会放大量测噪声并造成静止
                                # 上下漂移。慢拖只由方向/帧确认的
                                # SlowFollowGate 迁移。
                        held_cam = world_point_to_camera(
                            context.servo_state.hold_world, tcp_pos, tcp_rot, context.t_tcp_camera)
                        if np.linalg.norm(held_cam) > 1e-6:
                            target_cam = held_cam

                target_cam = depth_recovery.apply(
                    target_cam, recovery_weight,
                    trusted=visible and not bridged and not frozen_meas and not depth_recovery.holding
                    and not context.servo_state.kf_rejected_now)
                pos_err_cam = target_cam - target_desired
                pos_err_norm = float(np.linalg.norm(pos_err_cam))
                gains = context.lambda_gain_xyz
                joint_cap = settings.max_vel_joint
                alpha = settings.smooth_alpha
                accel_cap = settings.max_accel
                crossing = (reliable_xy and context.servo_state.ff_moving
                            and (moving_xy or np.linalg.norm(_kv[:2]) > stop_speed))
                if rings is not None:
                    # Use higher response only far from the centre. The slow
                    # profile, stale feedback and large joint lag retain the
                    # original ramp. Never exceed a lower configured limit.
                    now = time.monotonic()
                    chase_target = rings.chase_weight(context.max_vel_cart, table_feedback, now)
                    chase = smooth_chase(last_chase, chase_target, motion_dt)
                    joint_cap = min(joint_cap, 1.15 + .25 * chase)
                    alpha = min(alpha, .32 + .12 * chase)
                    accel_cap = min(accel_cap, 1.4 + .7 * chase)
                    near_gains = np.minimum(gains, 1.9)
                    gains = near_gains + (gains - near_gains) * chase
                    context.servo_state.in_deadband = not rings.tracking
                    pos_err_cam = (rings.wrist_error(observed_target[2], context.desired_depth,
                                                     settings.position_deadband, now, chase=chase)
                                   if ring_valid else np.zeros(3))
                    ring_error = pos_err_cam if ring_valid and rings.tracking else None
                    pos_err_norm = float(np.linalg.norm(pos_err_cam))
                elif context.servo_state.in_deadband:
                    if pos_err_norm > settings.position_deadband * settings.deadband_hysteresis:
                        context.servo_state.in_deadband = False
                elif pos_err_norm < settings.position_deadband:
                    context.servo_state.in_deadband = True
                position_velocity = settings.servo_direction * gains * pos_err_cam
                v_cam = np.zeros(6)
                if not context.servo_state.in_deadband:
                    v_cam[:3] = position_velocity
                elif crossing:
                    v_cam[:2] = position_velocity[:2]

                context.servo_state.ff_taper_now = settings.ff_taper_dist
                context.servo_state.ff_approach_speed = 0.0
                context.servo_state.ff_scale_now = 0.0
                if rings is None and settings.vel_feedforward > 0.0:
                    if not settings.kf_enable and context.servo_state.prev_target_cam is not None:
                        if np.linalg.norm(target_cam - context.servo_state.prev_target_cam) < 0.06:
                            tv = (target_cam - context.servo_state.prev_target_cam) / dt
                            tv = np.clip(tv, -settings.ff_max_vel, settings.ff_max_vel)
                            context.servo_state.target_vel_f = (settings.ff_smooth * tv
                                               + (1 - settings.ff_smooth) * context.servo_state.target_vel_f)
                    context.servo_state.prev_target_cam = target_cam.copy()
                    if (context.servo_state.in_deadband and not crossing) or \
                            np.linalg.norm(context.servo_state.target_vel_f) < settings.ff_min_speed:
                        context.servo_state.target_vel_f = np.zeros(3)
                    else:
                        ff_scale, context.servo_state.ff_taper_now, context.servo_state.ff_approach_speed = \
                            adaptive_feedforward_scale(
                                pos_err_cam, context.servo_state.target_vel_f, settings.ff_taper_dist,
                                settings.ff_adaptive_taper_enable, settings.ff_taper_speed_ref,
                                settings.ff_taper_max_dist)
                        context.servo_state.ff_scale_now = ff_scale
                        feed = settings.vel_feedforward * context.servo_state.target_vel_f
                        v_cam[:2] += max(ff_scale, .45 * lateral_weight) * feed[:2]
                        if not context.servo_state.in_deadband:
                            v_cam[2] += ff_scale * feed[2]

                # 单手实测有效时，即使正在确认停手，死区外仍按位置误差跟随。
                if context.servo_state.hold_latch is not None or context.servo_state.slow_palm_seq is not None:
                    if not target_follow:
                        v_cam[:3] = 0.0
                elif (reliable_xy and settings.vel_feedforward > 0. and context.servo_state.ff_moving
                      and not context.servo_state.kf_rejected_now
                      and (not context.servo_state.in_deadband or crossing)):
                    image_xy_active = lateral.correct_xy(
                        v_cam[:2], context.kf.position()[2], settings.servo_direction * context.lambda_gain_xyz[:2],
                        settings.vel_feedforward, settings.ff_min_speed, settings.ff_max_vel)

                # The wrist catching a stopped palm can look like a fast reversal.
                # Keep braking until the next tick could reverse the command, then
                # use position feedback alone if the measured palm stayed put.
                max_reverse_step = settings.max_accel * dt * settings.reversal_accel_boost
                if (lateral_weight > 0. and not moving_xy and context.servo_state.ff_moving
                        and stop_observer is not None
                        and (v_cam[:2] @ pos_err_cam[:2]) * settings.servo_direction < 0.
                        and np.linalg.norm(context.servo_state.prev_cmd_vel[:2]) <= max_reverse_step
                        and stop_observer.quiet_during_sweep(obs_seq)):
                    v_cam[:2] = 0. if context.servo_state.in_deadband else position_velocity[:2]
                    image_xy_active = False

                # On a slow restart the filtered centre may still lie on the
                # old side. Suppress that short counter-command inside the deadband.
                if (moving_xy and context.servo_state.in_deadband and not image_xy_active
                        and stop_observer.opposes_restart(v_cam[:2], obs_time, settings.servo_direction)):
                    v_cam[:2] = 0.

                v_cam *= recovery_weight
                ori_err = compute_orientation_error(tcp_rot, context.desired_rotation)
                soft = context.max_vel_cart * np.tanh(v_cam[:3] / context.max_vel_cart)
                if rings is not None and chase and (rings.edge or high_speed):
                    # Ease the soft saturation earlier in the image plane on
                    # fast profiles. Keep the depth response and hard caps.
                    bounded = limit_norm(v_cam[:3], context.max_vel_cart)
                    xy_weight = rings.edge + .5 * high_speed * (1. - rings.edge)
                    soft[:2] += chase * xy_weight * (bounded[:2] - soft[:2])
                    soft[2] += chase * rings.edge * (bounded[2] - soft[2])
                v_cam[:3] = soft
                if trajectory is not None:
                    v_cam[:3] = limit_norm(v_cam[:3], context.max_vel_cart)
                    if not visible:
                        # Decelerate on a missed frame instead of pursuing the last
                        # offset at full speed until the observation watchdog fires.
                        v_cam[:3] = 0.
                    elif frozen_meas:
                        v_cam[2] = 0.
                v_cam[:3] *= min(brake_scale, flow_scale)

                reach_r = float(np.hypot(tcp_pos[0], tcp_pos[1]))
                context.servo_state.reach_r_now = reach_r
                reach_scale = 1.0
                att_target = 1.0
                if reach_r > settings.reach_soft_start:
                    dock = float(np.clip(
                        1.0 - pos_err_norm / settings.reach_dock_dist, 0.0, 1.0))
                    reach_scale = float(np.clip(
                        1.0 - (1.0 - settings.reach_min_scale)
                        * (reach_r - settings.reach_soft_start)
                        / max(settings.reach_soft_end - settings.reach_soft_start, 1e-6),
                        settings.reach_min_scale, 1.0))
                    att_target = 1.0 - (1.0 - reach_scale) * dock
                context.servo_state.reach_att += ((att_target - context.servo_state.reach_att)
                                 * min(1.0, dt / settings.reach_att_tau))
                v_cam[:3] *= context.servo_state.reach_att

                ori_angle = float(np.linalg.norm(ori_err))
                if rings is not None:
                    ori_weight = wrist_orientation_weight(ori_angle, settings.orientation_deadband)
                else:
                    ori_weight = float(ori_angle > settings.orientation_deadband)
                angular_world = settings.k_orientation * ori_weight * ori_err
                angular_world = np.clip(angular_world, -settings.max_vel_angular, settings.max_vel_angular)
                angular_world *= recovery_weight
                if rings is not None:
                    before_step = context.servo_state.prev_cmd_vel.copy()
                if rings is not None and not rings.tracking:
                    angular_world.fill(0.)
                    # Brake in joint space only, without any queued feed-forward.
                    context.servo_state.actual_velocity.fill(0.)
                    context.servo_state.prev_cmd_vel.fill(0.)

                target_reversing = (np.dot(v_cam[:3], context.servo_state.prev_cmd_vel) < 0)
                if (settings.reversal_fast_response
                        and np.dot(v_cam[:3], context.servo_state.actual_velocity[:3]) < 0):
                    # 不再把旧速度直接清零（会先完全停住再反向，产生
                    # 换向顿挫）；保留少量旧方向惯性，让 EMA 平滑穿零。
                    context.servo_state.actual_velocity[:3] *= settings.reversal_residual_scale
                context.servo_state.actual_velocity += ((v_cam - context.servo_state.actual_velocity)
                                       * scaled_alpha(alpha, motion_dt))

                dv_cmd = context.servo_state.actual_velocity[:3] - context.servo_state.prev_cmd_vel
                if target_reversing or np.dot(
                        context.servo_state.actual_velocity[:3], context.servo_state.prev_cmd_vel) < 0:
                    accel_cap *= settings.reversal_accel_boost
                max_dv = accel_cap * motion_dt
                dv_norm = float(np.linalg.norm(dv_cmd))
                if dv_norm > max_dv:
                    context.servo_state.actual_velocity[:3] = (context.servo_state.prev_cmd_vel
                                              + dv_cmd * (max_dv / dv_norm))
                # 死区内关节命令原本就会归零；这里进一步清除 EMA/加速度
                # 限制器中的低速残态，避免下一次死区边界波动带出旧速度。
                # 高速停靠不清零，仍由原有加速度限制器平顺衰减。
                context.servo_state.actual_velocity, context.servo_state.static_hold_now = context.static_vel_hold.update(
                    context.servo_state.actual_velocity,
                    stationary=(not context.servo_state.ff_moving
                                and (target_follow or context.servo_state.hold_latch is not None)),
                    in_deadband=context.servo_state.in_deadband,
                    enabled=settings.static_vel_hold_enable)
                if context.servo_state.static_hold_now:
                    context.servo_state.prev_cmd_vel[:] = 0.0
                else:
                    context.servo_state.prev_cmd_vel = context.servo_state.actual_velocity[:3].copy()

                # Allow the acceleration limiter to finish a normal XY stop.
                # Lost confidence or a protective hold always takes precedence.
                easing = (reliable_xy and not context.stationary_joint_hold_active[0]
                          and np.linalg.norm(context.servo_state.actual_velocity[:2]) > .01)
                velocity = context.servo_state.actual_velocity
                if crossing or easing:
                    if context.servo_state.in_deadband or context.servo_state.hold_latch is not None:
                        velocity = velocity.copy()
                        velocity[2] = 0.
                    if context.servo_state.hold_latch is not None:
                        angular_world[:] = 0.
                v_tcp = camera_velocity_to_tcp(velocity, context.t_tcp_camera)
                v_world = np.zeros(6)
                v_world[0:3] = tcp_rot @ v_tcp[0:3]
                v_world[3:6] = angular_world

                approaching_table = False
                if context.table_safety_enabled:
                    approaching_table = v_world[2] < 0 and min(tcp_pos[2], actual_tcp[2]) <= TABLE_HOME_HEIGHT_M
                    v_world[2], _ = limit_downward_velocity(v_world[2], tcp_pos[2], actual_tcp[2])

                limits = []
                if (context.boundary_home_speed > 0 or trajectory is not None) and context.table_safety_enabled:
                    if (context.boundary_home_speed > 0 and approaching_table and visible and not frozen_meas and not bridged
                            and not depth_recovery.holding and not rejected):
                        return_at_boundary(context, settings, '接近桌面下限')
                        reset_after_home = True
                        next_deadline = time.monotonic()
                        continue

                    limits = workspace_limits(tcp_pos, actual_tcp, v_world[:3], settings)
                    wall_touch = False
                    if limits:
                        clipped = project_velocity(v_world[:3], limits)
                        removed = v_world[:3] - clipped
                        wall_touch = bool(np.any(removed))
                        if wall_touch:
                            # Discard blocked outward momentum in both camera filters
                            # so reversal need not unwind a stored velocity first.
                            camera_delta = context.t_tcp_camera[:3, :3].T @ (tcp_rot.T @ removed)
                            context.servo_state.actual_velocity[:3] -= camera_delta
                            context.servo_state.prev_cmd_vel[:] -= camera_delta
                        v_world[:3] = clipped
                        # Joint projection must not undo the table's downward limit.
                        if min(tcp_pos[2], actual_tcp[2]) < SLOWDOWN_HEIGHT_M:
                            limits.append((np.array([0., 0., -1.]), max(0., -v_world[2])))
                else:
                    # Other camera profiles keep their existing edge behavior.
                    wall_touch = False
                    for ax in range(3):
                        if ((tcp_pos[ax] <= settings.workspace_min[ax] and v_world[ax] < 0)
                                or (tcp_pos[ax] >= settings.workspace_max[ax] and v_world[ax] > 0)):
                            v_world[ax] = 0.
                            wall_touch = True
                    v_world[:3], radial_touch = horizontal_radial_soft_wall(
                        tcp_pos, v_world[:3], settings.workspace_radius)
                    wall_touch = wall_touch or radial_touch
                context.servo_state.near_wall = bool(
                    np.any(tcp_pos < settings.workspace_min + 0.05)
                    or np.any(tcp_pos > settings.workspace_max - 0.05)
                    or tcp_radius > settings.workspace_radius - 0.05)

                manip = compute_manipulability(J_robot)
                if settings.damping_adaptive and manip < settings.manipulability_threshold:
                    damping = settings.damping_base * (1.0 + (settings.manipulability_threshold - manip) * 100)
                    v_world *= max(settings.min_manipulability_speed_scale,
                                   manip / settings.manipulability_threshold)
                else:
                    damping = settings.damping_base

                joint_vel = compute_damped_pseudoinverse(J_robot, damping) @ v_world
                joint_vel = np.clip(joint_vel, -joint_cap, joint_cap)
                if limits:
                    joint_vel = constrain_joint_velocity(joint_vel, J_robot, limits, joint_cap)
                if (context.servo_state.in_deadband and not crossing and not easing and
                        ori_angle <= settings.orientation_deadband):
                    joint_vel[:] = 0.0
                # 用适配层内部下发角（含 200Hz 斜坡）的差分估计本周
                # 实际相机 twist，下一周期从 KF 观测速度中扣除。
                # 这比直接用期望 joint_vel 更接近真实 deceleration：
                # 指令归零后斜坡仍在走，不能把相机当成已静止。
                if (context.t_tcp_camera is not None
                        and context.servo_state.prev_command_joints is not None):
                    qdot_cmd = ((current_joints - context.servo_state.prev_command_joints)
                                / max(float(dt), 1e-3))
                    # 控制周期抖动时防止差分被放大；正常斜坡本就在
                    # MAX_VEL_JOINT 内，钳位只影响异常采样。
                    qdot_cmd = np.clip(qdot_cmd,
                                       -settings.max_vel_joint, settings.max_vel_joint)
                    if np.all(np.isfinite(qdot_cmd)):
                        context.servo_state.prev_camera_twist = camera_twist_from_tcp(
                            J_robot @ qdot_cmd, tcp_rot, context.t_tcp_camera)
                    else:
                        context.servo_state.prev_camera_twist[:] = 0.0
                else:
                    context.servo_state.prev_camera_twist[:] = 0.0
                context.servo_state.prev_command_joints = current_joints.copy()

                # Recheck the observation and commit the SDK memory target
                # under one lock. FK/IK and all hardware reads stay outside.
                with (context.lock if rings is not None else nullcontext()):
                    if rings is not None and ring_valid:
                        current = context.observation
                        latest = current.measured_palm
                        now = time.monotonic()
                        if (not context.control.following or context.control.quit_requested.is_set()
                                or not 0 <= now - obs_time <= wrist_max_age
                                or current.frozen or current.ambiguous_palms):
                            rings.reset()
                            ring_valid = False
                        elif current.bridged or not current.visible:
                            rings.miss(now)
                            ring_valid = False
                        elif (not _wrist_target(latest, current.other_palm, current.ambiguous_palms)
                              or latest.visual_track is not measured_palm.visual_track):
                            rings.reset()
                            ring_valid = False
                        elif current.sequence != obs_seq:
                            # A continuous, newer measurement wins the current
                            # slot. Don't advance either ramp for the discarded step.
                            if (not retrying and current.sequence == obs_seq + 1 and current.measured_point is not None
                                    and obs_time < current.observed_at <= now
                                    and current.measured_point[2] > 0. and np.isfinite(current.measured_point).all()):
                                context.servo_state.actual_velocity[:3] = before_step
                                context.servo_state.prev_cmd_vel[:] = before_step
                                discarded_step = (t0, dt)
                                next_deadline = max(t0, next_deadline - settings.ctrl_rate)
                                continue
                            rings.reset()
                            ring_valid = False
                    protective_hold = depth_recovery.holding or identity_hold or (rings is not None and not ring_valid)
                    hold_enabled = (not target_follow and
                                    (context.stationary_joint_hold or context.allow_new_palm_position))
                    joint_vel = context.apply_stationary_joint_hold(
                        context.robot, hold_enabled or protective_hold,
                        (context.servo_state.hold_latch is not None and not easing) or protective_hold,
                        context.stationary_joint_hold_active, joint_vel)
                    if trajectory is not None:
                        if context.stationary_joint_hold_active[0] or protective_hold:
                            trajectory.reset()
                            joint_vel.fill(0.)
                        else:
                            down_cap = trajectory_downward_cap(v_world[2], tcp_pos[2], actual_tcp[2])
                            if down_cap < context.max_vel_cart or min(tcp_pos[2], actual_tcp[2]) <= SLOWDOWN_HEIGHT_M:
                                limits.append((np.array([0., 0., -1.]), down_cap))
                            joint_vel = trajectory.update(joint_vel, motion_dt, J_robot, limits,
                                                          settings.max_vel_joint, context.max_vel_cart)
                            trajectory_height_log = min(tcp_pos[2], actual_tcp[2])
                            orientation_log = math.degrees(ori_angle)
                    if context.stationary_joint_hold_active[0]:
                        context.servo_state.actual_velocity[:] = 0.0
                        context.servo_state.prev_cmd_vel[:] = 0.0
                    context.servo_state.last_joint_speed = float(np.linalg.norm(joint_vel))

                    if rings is not None and not rings.tracking and not np.any(joint_vel):
                        if not context.stationary_joint_hold_active[0]:
                            context.robot.hold()
                    else:
                        context.robot.joint_vel_cmd(joint_vel)
                    qd_cmd_log = joint_vel
                with context.lock:
                    context.control_status["joint_speed"] = float(np.linalg.norm(joint_vel))
                    _status = "贴墙滑动中" if wall_touch else ""
                    if rings is not None and not ring_valid and not depth_recovery.holding:
                        _status = _wrist_hold_reason(
                            frame_fields, visible=visible, bridged=bridged,
                            multiple=bool(ambiguous_palms or other_palm is not None))
                    elif identity_hold and (ambiguous_palms or fresh or frame_fields.get('hand_mode') == 'selecting'):
                        _status = "目标不明确，保持中，请只显示一只手"
                    elif identity_hold and not visible and frame_fields.get('hand_source') != 'rgb':
                        _status = "手掌丢失，保持位置"
                    elif depth_recovery.holding or identity_hold:
                        if context.confirm_palm_return:
                            _status = "深度跳变，保持中，等待目标手连续 3 帧实测"
                        elif context.allow_new_palm_position:
                            _status = "深度暂不可用，等待下一帧实测掌心"
                        else:
                            _status = (f"深度跳变，保持中，请将手移回原处或在画面中央约{context.desired_depth * 100:g}厘米处停稳"
                                       if depth_recovery.reference is not None else "等待连续有效深度帧")
                    if context.servo_state.reach_att < 0.95:
                        _status += ("" if not _status else " ") + \
                            f"伸展衰减x{context.servo_state.reach_att:.2f}"
                    context.control_status["error"] = _status
                    context.control_status["active"] = True

            except J5Fault:
                raise  # Latch a failed boundary return in run_servo_loop.
            except Exception as exc:
                context.robot.hold()
                context.servo_state.prev_camera_twist[:] = 0.0
                context.servo_state.prev_command_joints = None
                context.servo_state.hold_world = None
                context.servo_state.last_joint_speed = 0.0
                context.servo_state.settled_frames = 0
                with context.lock:
                    if context.table_safety_enabled:
                        context.control.following = False
                        context.control.gesture_start_allowed = False
                    context.control_status["error"] = (
                        f'伺服异常，已暂停: {exc}' if context.table_safety_enabled else str(exc))
                    context.control_status["active"] = False
        else:
            if trajectory is not None:
                trajectory.reset()
            context.stationary_joint_hold_active[0] = False
            context.servo_state.reset()
            context.kf.reset()
            context.lead_gate.reset()
            context.fast_start.reset()
            context.axis_q_gate.reset()
            context.static_vel_hold.reset()
            context.robot.hold()
            with context.lock:
                context.control_status["joint_speed"] = 0.0
                context.control_status["active"] = False
                if following and waiting_for_feedback:
                    context.control_status["error"] = "等待关节反馈，保持位置"
                elif following and rings is not None:
                    context.control_status["error"] = _wrist_hold_reason(
                        frame_fields, visible=visible, bridged=bridged,
                        multiple=bool(ambiguous_palms or other_palm is not None))
                elif following and context.servo_state.lost_counter > settings.lost_hold_frames:
                    context.control_status["error"] = "手掌丢失，保持位置"

        elapsed = time.monotonic() - cycle_start
        with context.lock:
            if rings is not None:
                _check_empty_scene(context, waiting_for_feedback)
                following = following and context.control.following
                # A discarded IK calculation never reaches this point. Advance
                # the ramp just once for the command that was actually sent.
                last_chase = chase if following and ring_valid and rings.tracking else 0.
            if not context.control.following:
                motion_mode = 'paused'
            elif rings is not None and ring_valid and not rings.tracking and not context.control_status["joint_speed"]:
                motion_mode = rings.mode
            elif (not context.control_status["active"] or not context.control_status["joint_speed"]):
                motion_mode = 'hold'
            else:
                motion_mode = 'following'
            context.control_status["motion_mode"] = motion_mode
            context.control_status["ctrl_dt_ms"] = cycle_dt * 1000.0
            context.control_status["ctrl_work_ms"] = elapsed * 1000.0
            context.control_status["ctrl_overruns"] = (
                context.control_status.get("ctrl_overruns", 0)
                + (1 if elapsed > settings.ctrl_rate else 0))
            context.control_status["target_age_ms"] = (
                measurement_age(t0, obs_time) * 1000.0 if obs_time > 0 else 0.0)
            context.control_status["lead_ms"] = lead_s * 1000.0
            context.control_status["lead_raw_ms"] = lead_raw_s * 1000.0
            context.control_status["lead_weight"] = context.servo_state.lead_weight_now
            context.control_status["lead_target_weight"] = context.servo_state.lead_target_weight
            context.control_status["kf_speed"] = kf_speed_now
            context.control_status["lead_error"] = lead_error_now
            context.control_status["ffm"] = context.servo_state.ff_moving
            context.control_status["hold_latched"] = context.servo_state.hold_latch is not None
            context.control_status["target_seq"] = obs_seq
            context.control_status["target_frozen"] = frozen_meas
            context.control_status["slow_active"] = context.servo_state.slow_active
        # The servo owns the mapper in combined 305 EKF mode. Both decisions
        # refer to the same camera snapshot, including frames with no valid depth.
        if context.owner_gripper is not None and pinch_sequence != last_pinch_sequence:
            with context.lock:
                mapper = context.owner_gripper
                if pinch_sequence != last_pinch_sequence + 1:
                    mapper.clear_observation()
                last_pinch_sequence = pinch_sequence
                allowed = (following and context.control.following and not context.control.servo_failed
                           and not context.control.returning_home and not waiting_for_feedback
                           and context.observation.pinch_sequence == pinch_sequence and pinch_sample is not None
                           and 0 <= time.monotonic() - pinch_sample[0] <= settings.target_stale_s
                           and ((context.confirm_palm_return and target_follow and measured_palm.solo
                                 and (ring_valid if rings is not None else measured_palm.uncontested)
                                 and pinch_sample[1] is measured_palm and not context.servo_state.kf_rejected_now)
                                or (continuity is not None and continuity.permits_pinch(
                                    pinch_sample[1], fresh=fresh, rejected=rejected))))
                if allowed:
                    _, _, pinch_px, landmarks, world = pinch_sample
                    if mapper.update_from_hand(pinch_px, landmarks, world):
                        moving = context.control_status["joint_speed"] > context.gripper_move_threshold
                        candidate = mapper.candidate(moving)
                        if candidate is not None:
                            context.robot.set_gripper_deg(candidate)
                            mapper.committed(candidate)
                else:
                    mapper.clear_observation()
        publish_live = (context.live_publisher is not None
                        and context.live_publisher.due(t0))
        if context.diag_recorder is not None or publish_live:
            target_values = ([""] * 3 if target_cam is None
                             else np.asarray(target_cam).tolist())
            kv_log = _kv_raw if settings.kf_enable else _zero3
            with context.lock:
                status_snapshot = dict(context.control_status)
            q_scale_log = np.asarray(context.kf.q_scale, dtype=np.float64)
            if q_scale_log.ndim == 0:
                q_scale_log = np.full(3, float(q_scale_log))
            row = {
                **frame_fields, "motion_mode": motion_mode,
                "ring_chase": chase if ring_valid else 0.,
                "ring_chase_target": chase_target if ring_valid else 0.,
                "trajectory_height_m": trajectory_height_log,
                "trajectory_projection_rad_s": (trajectory.projection_delta
                                                if trajectory is not None and qd_cmd_log is not None else ""),
                "wrist_orientation_error_deg": orientation_log,
                "ring_edge": rings.edge if ring_valid and rings.tracking else 0.,
                "ring_error_xy_m": (float(np.linalg.norm(ring_error[:2]))
                                    if ring_valid and ring_error is not None else ""),
                "ring_owner_matched": int(ring_valid and measured_palm.matched_owner),
                "identity_decision": (continuity.decision if continuity and following else ""),
                "identity_owner_similarity": (continuity.owner_similarity if continuity and following else None),
                "identity_return_moving": (int(continuity.return_moving) if continuity and following else ""),
                "identity_reject_count": continuity.rejected if continuity and following else "",
                "identity_age_ms": (max(0., t0 - continuity.stamp) * 1000.
                                    if continuity and following and continuity.stamp is not None else ""),
                "identity_match_count": continuity.match_count if continuity and following else "",
                "host_time": f"{t0:.6f}", "dt_s": f"{cycle_dt:.6f}", "recomputed": int(retrying),
                "obs_time": obs_time if visible else "",
                "obs_bridged": int(bridged),
                "obs_stale": int(stale_observation),
                "seq": obs_seq, "new_obs": int(new_kf_meas),
                "following": int(following), "visible": int(visible),
                "frozen": int(frozen_meas), "kf_valid": int(context.kf.initialized),
                "ff_moving": int(context.servo_state.ff_moving),
                "hold_latch": int(context.servo_state.hold_latch is not None or
                                  (rings is not None and motion_mode in ('hold', 'standby', 'confirming'))),
                "solo_follow": int(target_follow and measured_palm.solo),
                "in_deadband": int(context.servo_state.in_deadband),
                "slow_active": int(context.servo_state.slow_active),
                "static_hold": int(context.servo_state.static_hold_now),
                "lead_weight": context.servo_state.lead_weight_now,
                "lead_raw_s": lead_raw_s, "lead_s": lead_s,
                "obs_age_ms": status_snapshot.get("target_age_ms", 0.0),
                "processing_ms": processing_ms,
                "ctrl_work_ms": elapsed * 1000.0,
                "overrun": int(elapsed > settings.ctrl_rate),
                "kf_q_scale_x": q_scale_log[0],
                "kf_q_scale_y": q_scale_log[1],
                "kf_q_scale_z": q_scale_log[2],
                "ff_taper_now": context.servo_state.ff_taper_now,
                "ff_approach_speed": context.servo_state.ff_approach_speed,
                "ff_scale": context.servo_state.ff_scale_now,
                "lateral_weight": lateral_weight,
                "image_xy_active": int(image_xy_active),
                "palm_stopped": int(palm_stopped),
                "palm_moving_xy": int(moving_xy),
                "stop_score": stop_observer.score if stop_observer is not None else None,
                "lateral_reversing": int(lateral.reversing),
                "palm_brake_scale": brake_scale,
                "optical_flow_speed_scale": flow_scale,
                "error_norm": (float(np.linalg.norm(
                    target_cam - np.array([0.0, 0.0, context.desired_depth])))
                    if target_cam is not None else ""),
                "kv_x": kv_log[0], "kv_y": kv_log[1], "kv_z": kv_log[2],
                "compensated_palm_speed": (compensated_speed_log
                                            if compensated_speed_log is not None else ""),
                "stationary_joint_hold": int(context.stationary_joint_hold_active[0]),
                "joint_speed": status_snapshot.get("joint_speed", 0.0),
                "q_cmd_valid": 1,
                "hw_time_used": int(hw_time_used),
                "error": status_snapshot.get("error", ""),
            }
            for axis in range(3):
                row[f"palm_input_{'xyz'[axis]}"] = palm_input[axis] if palm_input is not None else ""
                row[f"obs_{'xyz'[axis]}"] = observed_target[axis] if visible and observed_target is not None else ""
                row[f"target_{'xyz'[axis]}"] = target_values[axis]
            _publish_row(context, row, q_cmd_log, qd_cmd_log, publish_live)
        next_deadline = _wait_cycle(context, next_deadline)


def _wait_cycle(context, next_deadline):
    delay = next_deadline - time.monotonic()
    if delay > 0:
        context.stop_ctrl.wait(delay)
        return next_deadline
    # 超时后从当前时刻重新排期，不为补周期而连续空转。
    return time.monotonic()


def _freeze_gripper(robot, mapper):
    # Stop an unfinished J7 ramp at the SDK's current command, not its old goal.
    commanded = robot.get_gripper_command_deg()
    if not np.isfinite(commanded):
        raise ValueError('夹爪指令无效')
    robot.set_gripper_deg(commanded)
    mapper.clear_observation()
    mapper.last_sent = mapper.smoothed = commanded
    if mapper.filter_mode == 'one_euro':
        mapper.euro_filter.reset()
        mapper.euro_filter(commanded)


def _planar_tick(context, settings, t0, dt, following, just_started, feedback,
                 waiting_for_feedback, sample, visible, sequence, stamp, frame_fields, *, can_retry, cycle_start):
    """Return True only when a newer, continuous sample needs immediate recomputation."""
    planar = context.planar
    ready = fresh_frame = False
    was_anchored = planar.pose is not None
    message = ''
    velocity = None
    try:
        if following and not planar.page_active():
            raise ValueError('控制页面心跳超时')
        if not following or just_started or waiting_for_feedback:
            planar.reset()
            planar.last_sequence = sequence  # Discard everything captured before Start.
            if following:
                message = '等待关节反馈，保持位置' if waiting_for_feedback else '等待单手定位'
        else:
            ready, fresh_frame = planar.observe(sample if visible else None, sequence, stamp,
                                                time.monotonic(), settings.target_stale_s)
            if ready:
                previous = planar.ramp.previous.copy()
                velocity = planar.velocity(context, settings, feedback, min(dt, 3 * settings.ctrl_rate))
            else:
                message = frame_fields.get('depth_status') or ('等待单手定位' if visible else '手掌丢失，保持位置')
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        with context.lock:
            context.control.following = False
            context.control.gesture_start_allowed = False
            context.control_status['error'] = f'{exc}，已暂停'
        following = ready = False
        planar.reset()

    with context.lock:
        # Do not lose the anchor just because the next image arrived during IK.
        # A gap, a new track or any invalid frame still preempts this step.
        obs = context.observation
        now = time.monotonic()
        same_frame = obs.sequence == sequence
        continuous = (can_retry and ready and not same_frame and obs.visible and obs.observed_at <= now
                      and planar.continues(obs.planar_sample, obs.sequence, obs.observed_at))
        if (ready and context.control.following and obs.visible and (same_frame or continuous)
                and not context.control.quit_requested.is_set()
                and 0 <= now - stamp <= min(MAX_GAP_S, settings.target_stale_s)):
            if continuous:
                planar.ramp.previous[:] = previous
                return True
            speed = float(np.linalg.norm(velocity))
            if fresh_frame:
                planar.update_gripper(context.robot, sample, speed > context.gripper_move_threshold)
            if not planar.rings.tracking and not speed:
                context.robot.hold()
            else:
                context.robot.joint_vel_cmd(velocity)
        else:
            if ready:
                planar.reset()
                ready = False
            if following and was_anchored and planar.gripper is not None:
                _freeze_gripper(context.robot, planar.gripper)
            velocity = None
            speed = 0.
            context.robot.hold()
        if following and context.control.following:
            context.control_status['error'] = message
        _check_empty_scene(context, waiting_for_feedback)
        following = following and context.control.following
        mode = ('planar' if ready else 'hold') if following else 'paused'
        if following and ready and not planar.rings.tracking and not speed:
            mode = planar.rings.mode
            if mode == 'standby' and planar.target_limited:
                mode = 'planar_limit'
        context.control_status.update(motion_mode=mode, active=ready, joint_speed=speed,
                                      guide_center=planar.guide_center if ready else None)
        error = context.control_status['error']
        processing = context.observation.processing_ms

    live = context.live_publisher is not None and context.live_publisher.due(t0)
    if context.diag_recorder is not None or live:
        elapsed = time.monotonic() - cycle_start
        row = {**frame_fields, 'host_time': t0, 'dt_s': dt, 'seq': sequence, 'new_obs': int(fresh_frame),
               'recomputed': int(not can_retry),
               'following': int(following), 'motion_mode': mode, 'visible': int(visible),
               'hold_latch': int(mode != 'planar'), 'solo_follow': int(ready), 'q_cmd_valid': 1,
               'in_deadband': int(ready and not planar.rings.tracking),
               'joint_speed': speed, 'error': error, 'obs_time': stamp, 'processing_ms': processing,
               'obs_age_ms': max(0., t0 - stamp) * 1000 if stamp else '',
               'ctrl_work_ms': elapsed * 1000, 'overrun': int(elapsed > settings.ctrl_rate)}
        _publish_row(context, row, None, velocity, live)
    return False


def _publish_row(context, row, q_cmd_log, qd_cmd_log, publish_live):
    feedback = (context.feedback_sampler.snapshot()
                if context.feedback_sampler is not None else None)
    feedback_age = feedback_age_ms(
        feedback, time.monotonic(),
        feedback.get("rate_hz", context.feedback_hz) if feedback else context.feedback_hz)
    feedback_fresh = feedback_age is not None
    row.update({
        **({key: feedback.get(key, '') for key in J5_FIELDS} if feedback_fresh else {}),
        "fb_valid": int(feedback_fresh),
        "fb_time": (f"{feedback['time']:.6f}"
                    if feedback_fresh else ""),
        "fb_age_ms": feedback_age if feedback_fresh else "",
        "fb_read_ms": feedback["read_ms"] if feedback_fresh else "",
        "fb_source": feedback.get('source', '') if feedback else '',
        "fb_rate_hz": feedback.get("rate_hz", context.feedback_hz) if feedback_fresh else "",
        "tracking_err_max": (float(np.max(np.abs(
            feedback["actual"] - feedback["command"])))
            if feedback_fresh else ""),
    })
    if q_cmd_log is None:
        q_cmd_log = context.robot.get_command_pos()  # 仅读内存，待机时也记录当前指令
    motor_velocity = feedback.get("motor_velocity") if feedback_fresh else None
    for joint in range(6):
        row[f"qd_cmd_rad_s_{joint + 1}"] = qd_cmd_log[joint] if qd_cmd_log is not None else ""
        row[f"qd_motor_rad_s_{joint + 1}"] = motor_velocity[joint] if motor_velocity is not None else ""
        row[f"q_cmd_{joint + 1}"] = q_cmd_log[joint]
        row[f"q_act_{joint + 1}"] = (
            feedback["actual"][joint] if feedback_fresh else "")
        row[f"q_fb_cmd_{joint + 1}"] = (
            feedback["command"][joint] if feedback_fresh else "")
    row.update(gripper_command_fields(context.robot, *context.gripper_bounds))
    if context.diag_recorder is not None:
        context.diag_recorder.log(row)
    if publish_live:
        context.live_publisher.offer(row)
