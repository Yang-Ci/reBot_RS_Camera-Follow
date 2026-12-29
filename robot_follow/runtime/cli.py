"""Command-line interface for the local robot runtime."""

import argparse
import math
import os
import platform
from pathlib import Path

HOME_SPEED_LIMIT_DEG_S = math.degrees(0.5)  # DigitalTwin safe_home max_vel in rad/s

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="手掌跟随 + 捏合抓取 一体程序")
    p.add_argument("--distance", type=float, default=None,
                   help="期望相机到掌心距离（米），建议 0.20~0.50；"
                        "不传则用 config/follow.yaml 的 follow.distance")
    p.add_argument("--gain", type=float, default=None,
                   help="竖直/深度方向位置增益（Y/Z）；"
                        "不传则用 follow.yaml 的 follow.gain")
    p.add_argument("--gain-x", type=float, default=None,
                   help="水平方向（左右跟随）位置增益，左右晃动就调低它；"
                        "不传则用 follow.yaml 的 follow.gain_x")
    p.add_argument("--max-vel", type=float, default=None,
                   help="最大末端线速度 m/s；不传则用 follow.yaml 的 follow.max_vel")
    p.add_argument("--camera", choices=["gemini2", "gemini305", "gemini336", "d435i", "webcam"], default="gemini2",
                   help="相机型号：gemini2（默认）、gemini305、gemini336、d435i 或 webcam（电脑摄像头）")
    p.add_argument("--webcam-device", help="电脑摄像头的 uvc- 设备标识，多台时必填")
    p.add_argument("--linear-palm-filter", action="store_true",
                   help="Gemini 305 使用原线性掌心滤波器，方便与默认 EKF 对照")
    p.add_argument("--gemini2-urdf-pose", action="store_true",
                   help="兼容旧命令：Gemini 336 使用 URDF 名义相机位姿")
    p.add_argument("--home-j34-tolerance", type=float, default=2.0, metavar="DEG",
                   help="普通 HOME 的 J3/J4 实测偏差记录阈值，范围 2~4°")
    p.add_argument("--home-speed", type=float, default=HOME_SPEED_LIMIT_DEG_S, metavar="DEG_S",
                   help="普通 HOME 速度上限，默认 0.5 rad/s（约 28.65°/s），可调低")
    p.add_argument("--stationary-joint-hold", action=argparse.BooleanOptionalAction,
                   default=None, help="手掌静止时保持关节指令位置，默认使用相机配置。Gemini 305 有效单手始终在死区外跟随")
    p.add_argument("--keep-gripper-position", action="store_true",
                   help="与 --no-gripper 一起使用：保持夹爪当前位置")
    p.add_argument("--ir-emitter", choices=["auto", "on", "off"], default="auto",
                   help="红外投影：auto=纯视觉时关闭；on=保留投影；off=关闭（仅 --no-arm）")
    p.add_argument("--fps", type=int, default=None,
                   help="相机帧率，默认取 config/follow.yaml 的 follow.fps；"
                        "Gemini2 支持 60，高速跟随建议 60")
    p.add_argument("--follow-cfg",
                   default=None,
                   help="自定义跟随参数；未指定时使用 follow.yaml 和相机对应参数")
    p.add_argument("--grasp-cfg",
                   default=str(PROJECT_ROOT / "config" / "grasp.yaml"),
                   help="捏合→夹爪映射配置文件路径")
    p.add_argument("--detector-backend", default=os.environ.get("REBOT_DETECTOR_BACKEND"),
                   choices=["auto", "gpu", "cpu"],
                   help="手掌检测推理后端：默认读取 REBOT_DETECTOR_BACKEND，Linux x86_64 有渲染设备时 305 默认 auto，其他默认 cpu；"
                        "auto=优先GPU，初始化失败时回退CPU")
    p.add_argument("--color-exposure", type=float, default=None, metavar="MS",
                   help="彩色手动曝光（毫秒）：不填=用 follow.yaml 的"
                        " color_exposure_ms（默认 0=自动）。快速挥手时"
                        "MediaPipe 整帧掉检（palm=None）可试 5~8——压运动"
                        "模糊，代价是画面变暗；暗光环境不要用")
    p.add_argument("--no-follow", action="store_true",
                   help="仅捏合夹爪：手臂保持不动（此模式无需手眼标定）")
    p.add_argument("--no-gripper", action="store_true",
                   help="仅手掌跟随：夹爪保持打开（不做捏合控制，减少遮挡）")
    p.add_argument("--no-arm", action="store_true",
                   help="纯视觉演练：不连接机械臂，只验证检测与映射")
    p.add_argument("--home-file", default=None,
                   help="指定自己保存的六轴绝对电机角 HOME JSON（弧度）。省略时只读本机 config/home_pose.json，项目不附带起点")
    p.add_argument("--allow-home-limit-recovery", action="store_true",
                   help="允许从软限位外向内移动到近限位 J2 HOME（需先确认路径安全）")
    p.add_argument("--home-j2-command-offset", type=float, default=0.0, metavar="DEG",
                   help="近限位 HOME 的 J2 指令补偿（0~2°）；实际到位仍按示教角检查")
    p.add_argument("--headless", action="store_true",
                   help="无窗口模式（SSH/远程场景；按 q 键或 Ctrl+C 退出）")
    p.add_argument("--web-control", action="store_true",
                   help="由本机网页进程接收跟随启停信号，键盘快捷键由网页处理")
    p.add_argument("--web-auto-follow", action="store_true",
                   help="已停用：HOME 到位后需要主动启动跟随")
    args = p.parse_args(argv)
    if args.detector_backend is None:
        use_gpu = (args.camera == "gemini305" and platform.system() == "Linux"
                   and platform.machine() == "x86_64"
                   and any(os.access(path, os.R_OK | os.W_OK) for path in Path("/dev/dri").glob("renderD*")))
        args.detector_backend = "auto" if use_gpu else "cpu"
    if args.detector_backend not in ("auto", "gpu", "cpu"):
        p.error("REBOT_DETECTOR_BACKEND 必须为 cpu、gpu 或 auto")
    if args.webcam_device and args.camera != 'webcam':
        p.error('--webcam-device 仅适用于 --camera webcam')
    if args.camera == 'webcam':
        if args.no_follow or args.distance is not None or args.color_exposure is not None or args.ir_emitter != 'auto':
            p.error('电脑摄像头仅支持相对平面跟随，不使用距离、红外或曝光参数')
        if args.web_control and (args.webcam_device or not os.environ.get('REBOT_CAMERA_SERIAL')):
            p.error('请在真机控制中选择电脑摄像头')
    return args
