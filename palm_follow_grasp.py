#!/usr/bin/env python3
"""
手掌跟随 + 捏合抓取 一体主程序（B601 RS + Gemini / RealSense）
=================================================================
一个脚本同时实现两个功能（共用一台相机、一次 MediaPipe 检测、一条 CAN 总线）：

  【跟随】掌心 3D（相机系）→ 误差 e = P_cam - [0,0,d]
         → 目标速度前馈 + 分方向增益 → tanh 软饱和
         → 相机系速度 → 伴随变换到 TCP → 世界系 twist
         → 阻尼伪逆雅可比（可操作度奇异保护）→ 关节速度 → 适配层积分下发
         （包含前馈、分方向增益、软饱和与换向平滑）

  【抓取】拇指尖(4)—食指尖(8) 像素距离 → One Euro 滤波 → 线性映射为
         夹爪 J7 目标角度（度）→ 随关节指令经 rebot_control
         第 7 通道下发（单一 CAN 主机，无总线冲突）。

运行模式：
    python palm_follow_grasp.py                  # 跟随 + 夹爪（完整模式）
    python palm_follow_grasp.py --no-gripper     # 仅手掌跟随（夹爪保持打开）
    python palm_follow_grasp.py --no-follow      # 仅捏合夹爪（手臂保持不动，
                                                 #   无需手眼标定，可先验证夹爪映射）
    python palm_follow_grasp.py --no-arm         # 纯视觉演练（不碰硬件）
    python palm_follow_grasp.py --headless       # 无窗口模式（SSH 场景，q 键退出）

操作：
    R        : 请求开始跟随（--no-follow 时无效）
    g / 空格 : 暂停跟随
    q        : 退出（停止并保持 → 缓慢回零 → 失能）
    Esc      : 请求退出并回零，不是硬件急停

⚠️ 首次运行前：
    1. 夹爪开合标定：tools/gripper_j7_calibrate.py（结果写入 config/grasp.yaml）
    2. 核对相机 URDF 位姿，手动设置本机 HOME，命令行用 --home-file 指定已保存的起点
    3. 先用固定假目标低速测试跟随（--gain 1.5 --max-vel 0.10），再上真人手
"""

import copy
import os
from pathlib import Path
import sys
import json
import time
import threading
import queue
import signal
from datetime import datetime

import numpy as np
import cv2
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from robot_follow.configuration.gripper import GripperSettings, load_grasp_cfg
from robot_follow.configuration.follow import FollowConfiguration
from robot_follow.configuration.motion import resolve_motion_options
from robot_follow.configuration.validation import validate_follow_cfg
from robot_follow.control.feedback import (verify_home_joint_position,
    near_limit_j2_floor, near_limit_feedback_error as near_limit_feedback_error,
    feedback_corrected_joints as feedback_corrected_joints)
from robot_follow.perception.ir_filter import in_ir_gripper_region, ir_gripper_detection
from robot_follow.perception.depth import (DepthGate, PALM_SUPPORTED_MARGIN_M,
                                           REACQUISITION_DEPTH_MARGIN_M)
from robot_follow.control.planar import PlanarFollower
from robot_follow.control.hand_rings import (HandRings, START_DEG, STOP_DEG, CONFIRM_S,
                                             FAST_START_DEG, FAST_CONFIRM_S)
from robot_follow.presentation.hand_rings import RingGuide
from robot_follow.runtime.webcam import run_webcam_vision
from robot_follow.perception.pipeline import HandPipeline
from robot_follow.perception.scheduling import vision_cores
from robot_follow.hardware.camera import CameraSession, frame_coverage, stream_options
from robot_follow.perception.calibration import verify_orbbec_camera
from robot_follow.control.guards import (pause_outside_workspace, pause_runtime_workspace,
    apply_stationary_joint_hold)
from robot_follow.runtime.observation import TargetObservation
from robot_follow.runtime.control import EMPTY_RETURN_S, RunControl
from robot_follow.runtime.home import HomeOptions, initialize_home
from robot_follow.runtime.telemetry import LiveTelemetryPublisher, PhaseTelemetry
from robot_follow.perception.start_gesture import OpenPalmStartGate
from robot_follow.runtime.resources import RuntimeResources
from robot_follow.runtime.vision import VisionContext, VisionOptions, run_vision
from robot_follow.control.components import ServoComponents
from robot_follow.control.gripper import GripperMapper
from robot_follow.control.servo import ServoContext, ServoSettings, run_servo_loop
from robot_follow.runtime.cli import HOME_SPEED_LIMIT_DEG_S, parse_args
# Re-export earlier public helpers for existing scripts.
from robot_follow.control.kinematics import (
    compute_damped_pseudoinverse as compute_damped_pseudoinverse,
    compute_manipulability as compute_manipulability,
    rotation_matrix_to_axis_angle as rotation_matrix_to_axis_angle,
    compute_orientation_error as compute_orientation_error,
    skew, camera_velocity_to_tcp as camera_velocity_to_tcp)

from robot_follow.control.timing import CameraTimestampCalibrator
from robot_follow.runtime.diagnostics import HAND_FRAME_FIELDS, DiagnosticRecorder, ActualFeedbackSampler
from palm_detection import (PalmDetector, PalmTracker, OneEuroFilter,
                            LKPalmBridge,
                            get_median_depth, pixel_to_3d,
                            draw_palm, draw_landmarks, pinch_distance_px)
# 注意：RebotAdapter 在 main() 中惰性导入（--no-arm 模式不依赖 pinocchio/rebot_control）


# ─── 初始位姿 ────────────────────────────────────────────────
# 离线视觉模式不依赖本机示教文件。真机启动前必须验证选定的 HOME。
_HOME_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "home_pose.json")

# ─── 视觉伺服控制参数 ───────────────────────────────────────
# Legacy public constants remain available to existing integrations.
_legacy_follow_config = FollowConfiguration()
globals().update({key.upper(): value for key, value in vars(_legacy_follow_config).items()})
TOOL_OFFSET = _legacy_follow_config.tool_offset


def load_follow_cfg(path):
    """Load settings using the compatibility configuration instance."""
    return _legacy_follow_config.load_follow_cfg(path)



def load_camera_follow_cfg(camera, explicit_path, config_dir):
    """按相机叠加默认参数；显式配置始终优先。"""
    cfg = load_follow_cfg(explicit_path or os.path.join(config_dir, 'follow.yaml'))
    if camera in ('gemini305', 'gemini336', 'd435i') and explicit_path is None:
        profile_path = os.path.join(config_dir, f'follow_{camera}.yaml')
        with open(profile_path, encoding='utf-8') as f:
            profile = yaml.safe_load(f) or {}
        cfg['follow'].update(profile.get('follow', {}))
        cfg['workspace'].update(profile.get('workspace', {}))
        print(f'[配置] {camera} 默认跟随参数: {profile_path}', flush=True)
    return cfg


def apply_follow_cfg(cfg):
    """Compatibility API: update legacy exported settings for existing scripts."""
    _legacy_follow_config.apply_follow_cfg(cfg)
    globals().update({key.upper(): value for key, value in vars(_legacy_follow_config).items()})



# ═══ TCP 运动学适配 ═══

def compute_tcp_fk_and_jacobian(robot, joint_positions):
    """Compatibility entry point for TCP kinematics with the configured offset."""
    if hasattr(robot, 'tcp_pose_and_jacobian'):
        return robot.tcp_pose_and_jacobian(joint_positions, TOOL_OFFSET)
    from robot_follow.hardware.kinematics import tcp_pose_and_jacobian
    return tcp_pose_and_jacobian(robot, joint_positions, TOOL_OFFSET)


# ═══ 主程序 ═══

def main():
    with RuntimeResources() as resources:
        return _run(resources)


def _run(resources):
    args = parse_args()
    resources.web_control = args.web_control
    webcam = args.camera == 'webcam'
    d435i = args.camera == 'd435i'
    if args.web_auto_follow:
        raise ValueError('--web-auto-follow 已停用：HOME 后请按 R 或张开手掌 2 秒')
    web_shutdown_requested = [False]
    def request_web_shutdown(_sig, _frame):
        web_shutdown_requested[0] = True
    if args.web_control:
        # During HOME initialization defer shutdown until the normal cleanup
        # path is established; interrupting a move before it exists is unsafe.
        resources.original_sigint_handler = signal.signal(
            signal.SIGINT, request_web_shutdown)
    if args.gemini2_urdf_pose and args.camera != 'gemini336':
        raise ValueError('--gemini2-urdf-pose 仅适用于 --camera gemini336')
    if not np.isfinite(args.home_j34_tolerance) or not 2 <= args.home_j34_tolerance <= 4:
        raise ValueError('--home-j34-tolerance 必须在 2~4° 内')
    if not np.isfinite(args.home_speed) or not 0 < args.home_speed <= HOME_SPEED_LIMIT_DEG_S:
        raise ValueError('--home-speed 必须大于 0 且不超过 0.5 rad/s（约 28.65°/s）')
    if args.keep_gripper_position and not args.no_gripper:
        raise ValueError('--keep-gripper-position 需要同时指定 --no-gripper')
    home_joint_pos = None
    if not args.no_arm:
        home_path = args.home_file or _HOME_FILE
        if not os.path.isfile(home_path):
            raise ValueError(f'未找到 HOME 文件 {home_path}，请先在控制台设置起点，再用 --home-file 指定已保存的 HOME')
        from rebot_adapter import load_home_for_motion, load_soft_joint_limits, validate_home_target
        home_joint_pos = load_home_for_motion(home_path)
        print(f'[HOME] 采用六轴绝对电机角，来自 {home_path}', flush=True)
        lower, upper = load_soft_joint_limits()
        near_limit_preflight = validate_home_target(home_joint_pos, lower, upper,
                                                  enabled=args.allow_home_limit_recovery)
        if (not np.isfinite(args.home_j2_command_offset) or
                not 0 <= args.home_j2_command_offset <= 2 or
                (args.home_j2_command_offset and not near_limit_preflight)):
            raise ValueError('J2 指令补偿仅支持近限位 HOME，范围 0~2°')

    if not args.web_control:
        from pynput import keyboard as pynput_kb

    # 跟随参数：yaml 为默认值，命令行参数优先级更高
    config_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config')
    follow_cfg = load_camera_follow_cfg(args.camera, args.follow_cfg, config_dir)
    if args.camera == 'gemini305' or webcam:
        follow_cfg['follow']['stationary_joint_hold'] = False
    elif args.stationary_joint_hold is not None:
        follow_cfg['follow']['stationary_joint_hold'] = args.stationary_joint_hold
    validate_follow_cfg(follow_cfg)
    print(f"[配置] 静止关节保持：{'开启' if follow_cfg['follow']['stationary_joint_hold'] else '关闭'}", flush=True)
    runtime_config = copy.deepcopy(_legacy_follow_config)
    # Match the existing SDK position sender. Set the period before deriving
    # the loss, coast and static-hold counters from durations in the profile.
    if d435i or webcam:
        runtime_config.ctrl_rate = .005
    runtime_config.apply_follow_cfg(follow_cfg)
    if not args.no_arm:
        if (d435i and not args.no_follow
                and runtime_config.workspace_min[1] <= -runtime_config.workspace_radius):
            print(f'[工作区] D435i 负 Y 方向按水平半径 {runtime_config.workspace_radius * 100:g} cm 限速，'
                  '请确认右侧净空、线缆余量和回零路径', flush=True)
        from rebot_adapter import validate_home_workspace
        validate_home_workspace(home_joint_pos, follow_cfg['workspace'], near_limit=near_limit_preflight)
    fcfg = follow_cfg["follow"]

    motion = resolve_motion_options(args, fcfg)
    desired_depth = motion.desired_depth
    lambda_gain_xyz = np.array(motion.gains)
    max_vel_cart = motion.max_velocity
    camera_fps = motion.camera_fps
    color_exposure_ms = motion.color_exposure_ms

    if args.ir_emitter == "off" and not args.no_arm:
        raise ValueError("--ir-emitter off 仅用于 --no-arm 纯视觉测试")

    follow_enabled = not args.no_follow
    grasp_enabled = not args.no_gripper

    # 捏合 → 夹爪映射配置
    grasp_cfg = load_grasp_cfg(args.grasp_cfg)
    grasp_cfg["gripper"]["enabled"] = (grasp_cfg["gripper"]["enabled"]
                                       and grasp_enabled)
    grasp_on = grasp_cfg["gripper"]["enabled"] and not args.no_arm
    gripper_settings = GripperSettings.from_config(grasp_cfg)
    pinch_closed_px, pinch_open_px = gripper_settings.closed_px, gripper_settings.open_px
    grasp_smoothing, grasp_deadband = gripper_settings.smoothing, gripper_settings.deadband_deg
    pinch_filter_mode = gripper_settings.filter_mode
    gripper_closed_deg, gripper_open_deg = gripper_settings.closed_deg, gripper_settings.open_deg
    hold_while_moving = gripper_settings.hold_while_moving
    move_speed_thresh = gripper_settings.move_speed_threshold

    print("\n" + "=" * 60)
    print(f"手掌跟随 + 捏合抓取 (B601 RS + {args.camera})")
    print("=" * 60)
    if args.no_gripper and not args.no_arm:
        gripper_mode_text = ("HOLD (--no-gripper)" if args.keep_gripper_position
                             else "OPEN (--no-gripper)")
    elif grasp_cfg["gripper"]["enabled"] and args.no_arm:
        gripper_mode_text = "PREVIEW(仅预览)"
    else:
        gripper_mode_text = "ON" if grasp_on else "OFF"
    print(f"模式: follow={'ON' if follow_enabled else 'OFF'}  "
          f"gripper={gripper_mode_text}  "
          f"{'[纯视觉演练]' if args.no_arm else ''}"
          f"{'[无窗口]' if args.headless else ''}")

    # ── 相机位姿（仅跟随模式需要）──
    T_tcp_camera = None
    if follow_enabled and not args.no_arm and args.camera not in ('d435i', 'webcam'):
        from rebot_adapter import URDF_PATH
        from urdf_camera_pose import gemini2_nominal_tcp_camera, gemini305_nominal_tcp_camera, gemini336_nominal_tcp_camera
        pose = {'gemini2': gemini2_nominal_tcp_camera, 'gemini305': gemini305_nominal_tcp_camera,
                'gemini336': gemini336_nominal_tcp_camera}[args.camera]
        T_tcp_camera = pose(URDF_PATH, runtime_config.tool_offset)
        print(f'[相机位姿] {args.camera} 使用支架 CAD 名义位姿（未实测验证）；请核对实际安装和运动方向', flush=True)
        print(T_tcp_camera, flush=True)
    # ── 相机与检测 ──
    if args.camera == "d435i":
        from realsense_camera import RealSenseCamera as Camera
    elif webcam:
        from robot_follow.hardware.webcam import WebcamCamera as Camera
    else:
        from gemini2_camera import Gemini2Camera as Camera
    print(f"初始化 {args.camera} 相机（{camera_fps} fps）...")
    camera_kwargs = stream_options(args.camera, camera_fps)
    if webcam:
        camera_kwargs['serial'] = args.webcam_device
    else:
        camera_kwargs['color_exposure_ms'] = color_exposure_ms
    if args.web_control and os.environ.get('REBOT_CAMERA_SERIAL'):
        camera_kwargs['serial'] = os.environ['REBOT_CAMERA_SERIAL']
    if args.camera == "d435i":
        camera_kwargs["ir_emitter"] = ("off" if args.ir_emitter == "off" or
                                       (args.ir_emitter == "auto" and args.no_arm)
                                       else "on")
    def validate_camera(camera):
        if args.camera not in ("d435i", "webcam"):
            verify_orbbec_camera(camera, args.camera, None, require_calibration=False)

    camera_session = CameraSession(lambda: Camera(**camera_kwargs), validate_camera)
    resources.camera = camera_session
    cam = camera_session.open()
    ring_guide = RingGuide.for_camera(args.camera, cam)
    if ring_guide is not None and follow_enabled:
        print(f'[跟随圈] 启动 {START_DEG:g}°，常规确认 {CONFIRM_S:g} 秒，'
              f'{FAST_START_DEG:g}° 以上同向 3 帧且至少 {FAST_CONFIRM_S*1000:g} ms 可提前启动，'
              f'停止 {STOP_DEG:g}°', flush=True)
    if follow_enabled and not args.no_arm and args.camera == "d435i":
        from rebot_adapter import URDF_PATH
        from urdf_camera_pose import d435i_nominal_tcp_camera
        T_tcp_camera = d435i_nominal_tcp_camera(URDF_PATH, runtime_config.tool_offset, has_color=cam.has_color)
        print(f"[相机位姿] D435i 使用 URDF 名义位姿（{'彩色' if cam.has_color else '红外'}光学坐标）；请核对实际安装和运动方向", flush=True)
        print(T_tcp_camera, flush=True)
    if webcam:
        cx, cy = cam.width / 2., cam.height / 2.
        print(f'[电脑摄像头] {cam.device_name} · {cam.width}×{cam.height} · 镜像，固定基座 Y/Z 平面')
    else:
        fx, fy, cx, cy = cam.fx, cam.fy, cam.cx, cam.cy
    if args.camera == 'gemini305' or (args.camera == 'd435i' and cam.has_color):
        angles, spans = frame_coverage(cam, desired_depth)
        print(f'[{args.camera}] RGB 内参估算 FOV {angles[0]:.1f}° × {angles[1]:.1f}°，'
              f'{desired_depth*100:.1f} cm 处覆盖 {spans[0]*100:.1f} × {spans[1]*100:.1f} cm')

    def project_pixel(u, v, depth):
        if args.camera in ("d435i", "gemini305", "gemini336"):
            xy = cv2.undistortPoints(np.array([[[u, v]]], dtype=np.float64),
                                     camera_session.camera.camera_matrix,
                                     camera_session.camera.dist_coeffs)[0, 0]
            return xy[0] * depth, xy[1] * depth, depth
        return pixel_to_3d(u, v, depth, fx, fy, cx, cy)
    # 捏合像素阈值按 640 宽标定（grasp.yaml 中 closed_px/open_px）；
    # 相机实际分辨率不同时（如 60fps 模式下 1280x720）按比例自动换算
    # D435i 848×480 expands the horizontal crop with unchanged focal length.
    pinch_scale = 1.0 if args.camera == 'd435i' else cam.width / 640.0
    if gripper_settings.palm_ratio_range is None and pinch_scale != 1.0:
        pinch_closed_px *= pinch_scale
        pinch_open_px *= pinch_scale
        print(f"[配置] 相机宽度 {cam.width}px，捏合阈值自动 x{pinch_scale:.2f}: "
              f"{pinch_closed_px:.0f}px / {pinch_open_px:.0f}px")
    desired_u, desired_v = int(round(cx)), int(round(cy))   # 期望掌心点 = 画面中心

    print("初始化手掌检测...")
    ir_image = (args.camera == "d435i" and not getattr(cam, "has_color", True))
    d435i_rgb = args.camera == 'd435i' and not ir_image
    if ir_image:
        print("[检测器] 红外模式：9px 中值滤波，检测阈值 0.3；启用夹爪区域过滤")
        detector = PalmDetector(backend=args.detector_backend, lock_target=True,
                                min_detection_confidence=0.3,
                                min_presence_confidence=0.3)
    elif args.camera == "gemini305" or d435i_rgb or webcam:
        # MediaPipe creates CPU workers here. Restore the main thread's
        # affinity before starting the robot, feedback and servo threads.
        with vision_cores(d435i_rgb and args.detector_backend != 'gpu'):
            detector = PalmDetector(backend=args.detector_backend, lock_target=True)
    else:
        detector = PalmDetector(backend=args.detector_backend)
    resources.detector = detector
    # 检测+跟踪混合：掉检帧光流桥接（hybrid 系列参数见 follow.yaml）
    lk_bridge = LKPalmBridge(
        enable=bool(fcfg.get("hybrid_track_enable", True)),
        max_frames=int(fcfg.get("hybrid_max_frames", 15)),
        box_half=int(fcfg.get("hybrid_box_half", 45)),
        max_step_px=float(fcfg.get("hybrid_max_step_px", 90.0)))

    preview_writer = None
    startup_preview = None
    if args.web_control and os.environ.get('REBOT_WEB_PREVIEW_PATH'):
        try:
            from web_camera_preview import CameraPreviewWriter, StartupCameraPreview
            preview_writer = CameraPreviewWriter(os.environ['REBOT_WEB_PREVIEW_PATH'],
                                                stabilize=args.camera == 'gemini305' or d435i_rgb,
                                                rgb_only=webcam, ring_guide=ring_guide)
            resources.preview_writer = preview_writer
            startup_preview = StartupCameraPreview(cam, preview_writer)
            resources.startup_preview = startup_preview
            print('[网页相机] 初始化期间预览已启动', flush=True)
        except Exception as exc:
            if preview_writer is not None:
                preview_writer.close()
                preview_writer = None
                resources.preview_writer = None
            print(f'[网页相机] 预览不可用: {exc}', flush=True)

    # ── 机械臂 ──
    robot = None
    live_publisher = None
    desired_rotation = None
    near_limit_home = False
    if not args.no_arm:
        from rebot_adapter import RebotAdapter, validate_home_recovery
        print("初始化机械臂...")
        robot = RebotAdapter()
        resources.robot = robot

        # Some versions of the arm SDK install their own SIGINT handler even
        # with the keyboard listener disabled. Restore the web lifecycle so
        # shutdown remains coordinated and return telemetry stays available.
        if args.web_control:
            signal.signal(signal.SIGINT, request_web_shutdown)

        if args.web_control:
            try:
                live_publisher = LiveTelemetryPublisher.from_environment()
                if live_publisher is not None:
                    live_publisher.start()
                    resources.live_publisher = live_publisher
                    resources.phase_telemetry = PhaseTelemetry(robot, live_publisher,
                        gripper_bounds=(gripper_closed_deg, gripper_open_deg)).start()
                    resources.phase_telemetry.set_phase('home')
            except (OSError, ValueError, RuntimeError) as exc:
                print(f'[网页] 实时状态不可用: {exc}', flush=True)

        try:
            result = initialize_home(
                robot, home_joint_pos,
                HomeOptions(allow_limit_recovery=args.allow_home_limit_recovery,
                            j2_command_offset_deg=args.home_j2_command_offset,
                            j34_tolerance_deg=args.home_j34_tolerance,
                            speed_deg_s=args.home_speed, follow_enabled=follow_enabled),
                validate_recovery=validate_home_recovery,
                tcp_kinematics=compute_tcp_fk_and_jacobian,
                cancel_requested=lambda: web_shutdown_requested[0])
            near_limit_home = result.near_limit
            desired_rotation = result.desired_rotation
            if startup_preview is not None and not startup_preview.stop():
                raise RuntimeError('相机预览线程未能退出，无法安全转交相机')
            startup_preview = None
            resources.startup_preview = None
        except InterruptedError:
            if web_shutdown_requested[0]:
                print('[HOME] 已收到退出请求，进入回零流程', flush=True)
                return
            raise
        except BaseException:
            print('[HOME] 初始化失败，保持后安全回零并失能', file=sys.stderr, flush=True)
            raise

    if startup_preview is not None:
        if not startup_preview.stop():
            raise RuntimeError('相机预览线程未能退出，无法安全转交相机')
        startup_preview = None
        resources.startup_preview = None

    # --no-gripper 是“不做捏合控制”，不是“夹爪保持当前角度”：
    # 夹爪打开可减少对腕部相机的视野遮挡。仍然只走 J7 适配层，
    # 与 6 关节共用单一 CAN 主机，不另开 motorbridge。
    if robot is not None and robot.is_stopping():
        print('[安全] 控制器已停机，程序退出', flush=True)
        return
    if args.no_gripper and robot is not None and not args.keep_gripper_position:
        robot.set_gripper_deg(gripper_open_deg)
        print(f"[夹爪] --no-gripper：保持打开 {gripper_open_deg:.1f}°"
              "（不做捏合控制）")
    elif args.no_gripper and robot is not None:
        print('[夹爪] 保持当前位置（不做捏合控制）', flush=True)

    # 夹爪平滑初值 = 当前实际角度，避免启动瞬间夹爪猛动
    if robot is not None:
        smoothed_gripper_deg = robot.get_gripper_deg()
    else:
        smoothed_gripper_deg = (gripper_closed_deg + gripper_open_deg) / 2.0
    pinch_oe = OneEuroFilter(
        gripper_settings.min_cutoff, gripper_settings.beta)
    gripper_mapper = GripperMapper(
        closed_px=pinch_closed_px, open_px=pinch_open_px,
        closed_deg=gripper_closed_deg, open_deg=gripper_open_deg,
        initial_deg=smoothed_gripper_deg, filter_mode=pinch_filter_mode,
        smoothing=grasp_smoothing, deadband=grasp_deadband,
        hold_while_moving=hold_while_moving, euro_filter=pinch_oe,
        palm_ratio_range=gripper_settings.palm_ratio_range)

    # ── 共享状态 ────────────────────────────────────────────
    lock = threading.Lock()
    observation = TargetObservation()  # 访问由 lock 保护
    run_control = RunControl(following=False, gesture_start_allowed=not webcam)
    if follow_enabled and robot is not None:
        print('[跟随] HOME 已就绪，等待按 R' + ('' if webcam else ' 或张开手掌 2 秒'), flush=True)
        if d435i or webcam:
            print(f'[跟随] 连续 {EMPTY_RETURN_S:g} 秒未检测到手将回零失能并退出，提前按空格暂停可取消倒计时', flush=True)
    control_status = {"joint_speed": 0.0, "error": "", "active": False}

    bearing_depth = args.camera == 'gemini305' and not args.linear_palm_filter
    observation.guard_pinch = bool(robot is not None and follow_enabled and grasp_on
                                   and (d435i or (bearing_depth and runtime_config.kf_enable)))
    if webcam:
        print(f'电脑摄像头相对跟随，右 +Y、上 +Z，目标偏移 ≤ 10 cm，最大速度 {max_vel_cart:g} m/s')
    elif follow_enabled:
        feedforward = '双圈横向短时补偿' if d435i else runtime_config.vel_feedforward
        print(f"跟随参数: 距离 {desired_depth}m  "
              f"gain(x/y/z)={lambda_gain_xyz.tolist()}  "
              f"max_vel={max_vel_cart}  前馈={feedforward}")
        if runtime_config.kf_enable:
            print(f"掌心滤波器: {'视线与深度 EKF' if bearing_depth else '线性 KF'}", flush=True)
            print(f"卡尔曼: Q={runtime_config.kf_q} R={runtime_config.kf_r} Rxy={runtime_config.kf_r_xy} Rz={runtime_config.kf_r_z} "
                  f"lead={'动态' if runtime_config.kf_dynamic_lead else '固定'} "
                  f"base={runtime_config.kf_lead_ms}ms max={runtime_config.kf_lead_max_ms}ms  "
                  f"速度死区={runtime_config.ff_kf_deadband_off}/{runtime_config.ff_kf_deadband_on}m/s")
            print(f"自适应lead: {'ON' if runtime_config.kf_lead_adaptive else 'OFF'} "
                  f"(近端={runtime_config.kf_lead_near_dist:.3f}m 全量={runtime_config.kf_lead_full_dist:.3f}m "
                  f"攻/释={runtime_config.kf_lead_attack_tau:.3f}/{runtime_config.kf_lead_release_tau:.3f}s)")
            print(f"静止快速退出: {'ON' if runtime_config.kf_fast_start_enable else 'OFF'} "
                  f"({runtime_config.kf_fast_start_frames}帧 / {runtime_config.kf_fast_start_dist:.3f}m)  "
                  f"eye-in-hand 自运动补偿: ON")
            print(f"静止稳定: 基准Q保护={'ON' if runtime_config.kf_axis_adapt_static_guard else 'OFF'} "
                  f"静止Q倍率={runtime_config.kf_static_q_scale:.2f} "
                  f"残余速度保持={'ON' if runtime_config.static_vel_hold_enable else 'OFF'} "
                  f"(≤{runtime_config.static_vel_hold_speed:.3f}m/s, "
                  f"{runtime_config.static_vel_hold_delay_s:.3f}s)")
    if grasp_on or (grasp_cfg["gripper"]["enabled"] and args.no_arm):
        if gripper_settings.palm_ratio_range:
            lo, hi = gripper_settings.palm_ratio_range
            inputs = f"指尖距离 / 掌长 {lo:g}–{hi:g}（3 帧中值）"
        else:
            inputs = f"指尖距离 {pinch_closed_px:.0f}–{pinch_open_px:.0f}px"
        print(f"夹爪映射: {inputs} → {gripper_closed_deg:.1f}–{gripper_open_deg:.1f}°"
              f"  滤波={pinch_filter_mode}"
              + ("  [手臂运动时冻结]" if hold_while_moving else ""))
    print("操作: R 开始跟随 | g/空格 暂停跟随 | q/Esc/Ctrl+C 退出并安全回零")
    print("=" * 60 + "\n")

    # ── 键盘监听 ────────────────────────────────────────────
    def pause_tracking():
        if not follow_enabled:
            print("\n[跟随] 当前为 --no-follow 模式，跟随不可用")
            return
        with lock:
            run_control.following = False
            run_control.clear_empty_scene()
            if '秒后自动回零' in control_status.get('error', ''):
                control_status['error'] = '手动暂停，按 R 或点击开始跟随恢复'
            run_control.gesture_start_allowed = False
            if run_control.returning_home:
                run_control.cancel_home.set()
        print("\n[跟随] 暂停（保持当前位置）")

    def on_press(key):
        try:
            if key.char in ('r', 'R'):
                if follow_enabled:
                    with lock:
                        run_control.following = not (run_control.servo_failed or run_control.returning_home)
                        run_control.gesture_start_allowed = False
            elif key.char == 'g':
                pause_tracking()
            elif key.char == 'q':
                run_control.quit_requested.set()    # headless 模式下的退出通道
        except AttributeError:
            if key == pynput_kb.Key.space:
                pause_tracking()
            elif key == pynput_kb.Key.esc:
                run_control.quit_requested.set()    # Esc = 退出并安全回零（统一退出路径）

    web_commands = queue.SimpleQueue()
    previous_handlers = resources.previous_handlers
    web_ready_path = os.environ.get('REBOT_WEB_READY_PATH') if args.web_control else None
    resources.web_ready_path = web_ready_path
    if args.web_control:
        # Signal handlers only enqueue; the servo thread applies explicit,
        # idempotent state changes, independent of camera frame delivery.
        for sig, enabled in ((signal.SIGUSR1, True), (signal.SIGUSR2, False)):
            previous_handlers[sig] = signal.signal(sig, lambda _sig, _frame, value=enabled: web_commands.put(value))
        kb_listener = None  # browser handles keys; avoids double toggles from pynput
    else:
        kb_listener = pynput_kb.Listener(on_press=on_press)
        resources.keyboard = kb_listener
        kb_listener.start()

    # ── 伺服控制线程（--no-arm 时不启动）───────────
    stop_ctrl = threading.Event()
    resources.stop_event = stop_ctrl
    servo_components = ServoComponents.from_configuration(runtime_config, bearing_depth=bearing_depth)
    depth_oe = OneEuroFilter(runtime_config.depth_oe_min_cutoff, runtime_config.depth_oe_beta)
    stationary_joint_hold_active = [False]
    depth_gate = DepthGate(
        desired_depth=desired_depth, max_jump=runtime_config.z3d_max_jump,
        max_step=runtime_config.z3d_max_rate, freeze_seconds=runtime_config.z_freeze_max,
        depth_filter=depth_oe, direct_palm_depth=(args.camera == "gemini305"),
        palm_margin=REACQUISITION_DEPTH_MARGIN_M if d435i_rgb else PALM_SUPPORTED_MARGIN_M)
    hand_pipeline = None if webcam else HandPipeline(
        detector=detector, bridge=lk_bridge, tracker_factory=PalmTracker,
        depth_gate=depth_gate, median_depth=get_median_depth,
        sample_palm_interior=(args.camera == "gemini305" or d435i_rgb),
        project=project_pixel, infrared=ir_image)
    ctrl_thread = None
    timestamp_calibrator = CameraTimestampCalibrator(
        max_transport_s=runtime_config.camera_hw_max_transport_s)
    diag_recorder = None
    if (args.camera == 'gemini305' or d435i_rgb) and runtime_config.diag_enable:
        try:
            directory = Path(__file__).resolve().parent / 'logs'
            directory.mkdir(exist_ok=True)
            frame_path = directory / f"hand_{datetime.now():%Y%m%d_%H%M%S_%f}_{os.getpid()}.csv"
            resources.frame_recorder = DiagnosticRecorder(frame_path, fields=HAND_FRAME_FIELDS).start()
            print(f'[视觉日志] {frame_path}', flush=True)
        except OSError as exc:
            print(f'[视觉日志] 无法写入逐帧记录：{exc}', flush=True)
    if runtime_config.diag_enable and robot is not None:
        log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(
            log_dir, "servo_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            + f"_{os.getpid()}.csv")
        try:
            diag_recorder = DiagnosticRecorder(log_path, runtime_config.diag_queue_size).start()
            resources.diagnostic_recorder = diag_recorder
            print(f"[诊断] 高频日志: {log_path}")
        except OSError as exc:
            print(f"[诊断] 日志初始化失败，不影响控制: {exc}")
            diag_recorder = None
    feedback_sampler = None
    # Every supported camera uses actual feedback for table and joint protection.
    feedback_hz = 5.0
    if robot is not None:
        cached = False
        if (args.camera in ('gemini305', 'd435i', 'webcam') and not near_limit_home
                and hasattr(robot, 'get_cached_feedback')):
            try:
                direct, _ = robot.get_paced_feedback(stop_ctrl)
                actual, _, _ = robot.get_cached_feedback()
                if not np.allclose(actual, direct, rtol=0., atol=np.deg2rad(.5)):
                    raise ValueError('缓存角与直接读数偏差超过 0.5°')
                cached = True
                feedback_hz = 100.0
            except Exception as exc:
                print(f'[反馈] HOME 缓存核对失败，使用 5 Hz 逐轴反馈：{exc}', flush=True)
        try:
            paced = not cached
            feedback_sampler = ActualFeedbackSampler(
                robot, hz=feedback_hz, cached=cached, paced=paced,
                log_velocity=args.camera == 'gemini305' and diag_recorder is not None,
            ).start()
            resources.feedback_sampler = feedback_sampler
            source = 'SDK 缓存' if cached else '逐轴读取' if paced else '直接读取'
            print(f'[反馈] {source}，目标 {feedback_hz:g} Hz', flush=True)
        except Exception as exc:
            print(f"[诊断] 实际关节采样启动失败，已禁用: {exc}")
            feedback_sampler = None


    if robot is not None:
        servo_context = ServoContext(
            stop_ctrl=stop_ctrl,
            web_control=args.web_control,
            web_commands=web_commands,
            lock=lock,
            control=run_control,
            follow_enabled=follow_enabled,
            robot=robot,
            servo_state=servo_components.state,
            observation=observation,
            near_limit_home=near_limit_home,
            feedback_sampler=feedback_sampler,
            home_joint_pos=home_joint_pos,
            control_status=control_status,
            axis_q_gate=servo_components.axis_noise,
            kf=servo_components.target_filter,
            fast_start=servo_components.fast_start,
            slow_follow=servo_components.slow_follow,
            desired_depth=desired_depth,
            lead_gate=servo_components.lead,
            t_tcp_camera=T_tcp_camera,
            lambda_gain_xyz=lambda_gain_xyz,
            desired_rotation=desired_rotation,
            max_vel_cart=max_vel_cart,
            static_vel_hold=servo_components.static_hold,
            stationary_joint_hold=bool(fcfg['stationary_joint_hold']),
            stationary_joint_hold_active=stationary_joint_hold_active,
            diag_recorder=diag_recorder,
            live_publisher=live_publisher,
            feedback_hz=feedback_hz,
            compute_tcp_fk_and_jacobian=compute_tcp_fk_and_jacobian,
            pause_outside_workspace=pause_runtime_workspace,
            apply_stationary_joint_hold=apply_stationary_joint_hold,
            table_safety_enabled=True,
            gripper_bounds=(gripper_closed_deg, gripper_open_deg),
            owner_gripper=gripper_mapper if observation.guard_pinch else None,
            gripper_move_threshold=move_speed_thresh,
            allow_new_palm_position=(args.camera == "gemini305"),
            confirm_palm_return=d435i,
            smooth_trajectory=d435i,
            wrist_rings=HandRings() if d435i else None,
            stabilize_palm=(args.camera == "gemini305" or d435i_rgb),
            planar=PlanarFollower(gripper_mapper if grasp_on else None, ready_path=web_ready_path,
                                  image_size=(cam.width, cam.height)) if webcam else None,
            gesture_gripper=gripper_mapper if grasp_on and follow_enabled else None,
            palm_stop_transport_s=(fcfg.get("palm_stop_transport_ms", 0.) * .001
                                   if args.camera == "gemini305" and camera_fps == 60 else 0.),
            boundary_home_speed=min(args.home_speed, 15.) if args.camera == 'gemini305' else 0.,
            phase_telemetry=resources.phase_telemetry,
        )
        servo_settings = ServoSettings.from_configuration(runtime_config)
        if d435i or webcam:
            robot.command_period = servo_settings.ctrl_rate
        print(f'[伺服] 运动控制目标 {1 / servo_settings.ctrl_rate:g} Hz', flush=True)
        if resources.phase_telemetry is not None:
            resources.phase_telemetry.set_phase(None)
        ctrl_thread = threading.Thread(
            target=run_servo_loop, args=(servo_context, servo_settings), daemon=True)
        resources.control_thread = ctrl_thread
        ctrl_thread.start()
        if args.web_control and web_ready_path:
            try:
                with open(web_ready_path, 'x', encoding='ascii') as ready_file:
                    ready_file.write(str(os.getpid()))
            except OSError as exc:
                print(f'[网页] 无法发布就绪状态：{exc}', flush=True)

    vision_context = VisionContext(
        options=VisionOptions(
            headless=args.headless, web_control=args.web_control, no_arm=args.no_arm,
            follow_enabled=follow_enabled, gripper_enabled=grasp_cfg['gripper']['enabled'],
            infrared=ir_image, desired_u=desired_u, desired_v=desired_v,
            move_speed_threshold=move_speed_thresh,
            camera_hw_timestamp=runtime_config.camera_hw_timestamp_enable,
            wrist_rings=d435i,
            depth_filter_cutoff=runtime_config.depth_oe_min_cutoff,
            depth_filter_beta=runtime_config.depth_oe_beta, stabilize_preview=args.camera == 'gemini305' or d435i_rgb,
            camera_paced=args.camera == 'gemini305' or d435i_rgb),
        camera_session=camera_session,
        control_status=control_status,
        draw_landmarks=draw_landmarks,
        draw_palm=draw_palm,
        gripper_mapper=gripper_mapper,
        hand_pipeline=hand_pipeline,
        lock=lock,
        observation=observation,
        pinch_distance_px=pinch_distance_px,
        preview_writer=preview_writer,
        resources=resources,
        robot=robot,
        run_control=run_control,
        timestamp_calibrator=timestamp_calibrator,
        pause_tracking=pause_tracking,
        web_shutdown_requested=web_shutdown_requested,
        one_euro_filter=OneEuroFilter,
        startup_gate=OpenPalmStartGate() if follow_enabled and robot is not None and not webcam else None,
        request_start=lambda: web_commands.put('gesture'),
        ring_guide=ring_guide,
    )
    if webcam:
        run_webcam_vision(vision_context)
    else:
        run_vision(vision_context)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n错误: {exc}", file=sys.stderr, flush=True)
        import traceback
        traceback.print_exc()
        raise SystemExit(1) from exc
