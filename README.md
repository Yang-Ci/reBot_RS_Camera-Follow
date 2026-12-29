# reBot RS Camera Follow

基于腕部深度相机的 B601-RS 机械臂手掌跟随与夹爪控制项目。相机识别手掌位置，程序结合深度和机械臂运动学计算跟随指令；本地网页提供相机预览、关节状态、速度设置和真机控制。

## 致谢

感谢 [TonyWeyyy / Rebot_B601_RS_CV_Control](https://github.com/TonyWeyyy/Rebot_B601_RS_CV_Control) 提供的思路。

机械臂控制使用 [LAN-GER / rebot_control](https://github.com/LAN-GER/rebot_control)；网页模型使用 [Yang-Ci / ReBot_Arm_DigitalTwin_RS](https://github.com/Yang-Ci/ReBot_Arm_DigitalTwin_RS) 的数字孪生资源。相机支架来源及许可见[支架说明](models/wrist_camera/gemini2-gemini336-d435i/README.txt)和[模型说明](models/wrist_camera/README.md)。

## 功能

- 支持 Orbbec Gemini 2、Orbbec Gemini 305、Orbbec Gemini 336 和 RealSense D435i 的手掌视觉跟随；相机和机械臂的适配要求见下方说明。
- 通过手部关键点和深度图获取三维掌心位置，经过滤波、坐标变换和运动学计算生成机械臂指令。
- 支持拇指、食指捏合控制夹爪，也可以选择保持夹爪当前位置。
- 本地网页可预览相机与深度图、显示关节状态和三维模型，并调整跟随增益及速度。
- HOME 到位后可按 `R`、点击网页按钮，或持续张开手掌 2 秒开始跟随。Gemini 305 在普通工作区边缘减速并允许沿边移动和向内跟随。向下接近桌面触发返回 HOME，确认到位后张开手掌 1 秒可恢复跟随。

## 工作原理

```text
腕部相机                 视觉处理                          机械臂控制
RGB 图像 ───────┐    手掌关键点 ── 掌心像素 ──┐
               ├──→                         ├──→ 三维目标 ─→ 滤波与预测
对齐深度图 ─────┘    掌心附近深度采样 ────────┘                 │
                                                               ↓
              CAN ←── 关节速度 / 位置指令 ←── 雅可比逆解 ←── 坐标变换与伺服

手指关键点 ─→ 拇指 / 食指距离 ─→ 滤波与开合映射 ─→ 夹爪指令
本地网页   ─→ 控制程序启停、参数设置；接收状态并显示相机 / 机械臂模型
```

视觉线程负责相机取帧、手掌识别和深度采样；伺服线程读取最新目标，结合机械臂运动学计算关节指令。夹爪与手掌跟随共用手部检测结果。网页通过本机服务管理控制程序，并显示反馈、指令或估算状态；显示来源以页面标识为准。

## 项目结构

```text
reBot_RS_Camera-Follow/
├── palm_follow_grasp.py           # 手掌跟随与捏合抓取主入口
├── gemini2_camera.py              # Gemini 相机采集与对齐深度
├── realsense_camera.py            # RealSense 相机采集
├── rebot_adapter.py               # 机械臂控制库、运动学与 CAN 适配
├── web_camera_preview.py          # 网页彩色画面及深度小窗
├── config/                        # 跟随、夹爪、HOME 和标定配置
│   ├── follow.yaml                # 通用跟随参数
│   ├── follow_gemini336.yaml      # Gemini 336 默认叠加参数
│   ├── grasp.yaml                 # 捏合到夹爪的映射
│   ├── joint_offset.json          # 六轴模型偏移，默认全零
│   └── hand_landmarker.task       # MediaPipe 手部识别模型
├── robot_follow/                  # 主程序按职责拆分的模块
│   ├── configuration/             # 参数加载、覆盖与校验
│   ├── perception/                # 手掌检测、深度采样与跟踪
│   ├── control/                   # 滤波、视觉伺服、运动学与保护
│   ├── hardware/                  # 相机、运动学和硬件接口
│   ├── runtime/                   # 视觉循环、HOME、反馈与遥测
│   └── presentation/              # 本地画面和诊断展示
├── web/                           # 本地网页、控制服务和状态显示
│   ├── server.py                  # 网页服务与 API
│   ├── robot_process.py           # 真机控制进程和相机预览管理
│   ├── app.js / index.html / style.css
│   └── README.md                  # 网页使用与数据来源说明
├── assets/                        # RS 机械臂和腕部相机模型资源
├── vendor/rebot_control/          # 集成的机械臂控制器
├── models/wrist_camera/           # 相机模型、支架和许可证
│   ├── gemini2-gemini336-d435i/          # 平视支架的 STEP、STL、预览与说明
│   ├── gemini336.urdf             # Gemini 336 腕部模型
│   ├── meshes/                    # 相机和现有支架网格
│   └── source/  licenses/         # 原模型与许可
├── tools/                         # 标定、诊断和回归测试入口
├── tests/                         # 不连接真实机械臂的自动化测试
├── docs/                          # 技术手册与历史文档
├── requirements.txt               # 真机及视觉运行依赖
├── requirements-test.txt          # 离线回归依赖
└── requirements-d435i.txt         # D435i 视觉依赖
```

### 主要模块

| 位置 | 职责 |
| --- | --- |
| [`robot_follow/perception/`](robot_follow/perception/) | 手部关键点、掌心跟踪、深度处理、相机标定检查 |
| [`robot_follow/control/`](robot_follow/control/) | 三维目标滤波、视觉伺服、夹爪映射、运动学与桌面保护 |
| [`robot_follow/runtime/`](robot_follow/runtime/) | 启动和 HOME、视觉循环、运行状态、反馈采样与遥测 |
| [`robot_follow/hardware/`](robot_follow/hardware/) | 相机会话、运动学和硬件接口抽象 |
| [`web/`](web/) | 网页控制、相机预览、机械臂状态与模型展示 |
| [`tools/`](tools/) 和 [`tests/`](tests/) | 标定、诊断、假设备测试和回归脚本 |

## 相机共用平视支架

[支架文件夹](models/wrist_camera/gemini2-gemini336-d435i/)包含四个文件：

| 文件 | 用途 |
| --- | --- |
| [Gemini2_Gemini336_D435i_Mount.step](models/wrist_camera/gemini2-gemini336-d435i/Gemini2_Gemini336_D435i_Mount.step) | 可编辑 CAD 模型，单位 mm |
| [Gemini2_Gemini336_D435i_Mount.stl](models/wrist_camera/gemini2-gemini336-d435i/Gemini2_Gemini336_D435i_Mount.stl) | 可切片的打印模型，单位 mm |
| [Gemini2_Gemini336_D435i_Mount_preview.png](models/wrist_camera/gemini2-gemini336-d435i/Gemini2_Gemini336_D435i_Mount_preview.png) | 由 STL 生成的支架多视角预览 |
| [README.txt](models/wrist_camera/gemini2-gemini336-d435i/README.txt) | 尺寸、几何校核和来源说明 |

该平视版支架基于 Seeed 的原始模型，将相机固定面从约 15° 下倾调整为名义 0°。支架由 Gemini 2、Gemini 336 和 D435i 共用；相机的实际固定方式、光学方向与视野应在装配后核对。Gemini 2 的视场结果基于 CAD 几何校核，**尚未完成实物试装和相机画面验证**，不能代表其他相机的实测视场。

Gemini 2、D435i 和 Gemini 336 共用平视支架，网页和跟随程序使用各自对应的平视版 URDF；相机光学中心按型号分别设置。模型使用 CAD 名义装配，实际安装应在首次运行前核对，详见[腕部模型说明](models/wrist_camera/README.md)。

![Gemini 2、Gemini 336 和 D435i 支架预览](models/wrist_camera/gemini2-gemini336-d435i/Gemini2_Gemini336_D435i_Mount_preview.png)

Gemini 305 和 D405 使用另一款[共用支架](models/wrist_camera/meshes/Gemini305_D405_Mount.stl)：

![Gemini 305 和 D405 支架预览](models/wrist_camera/gemini305-d405/Gemini305_D405_Mount_preview.png)

## 环境与安装

项目面向 Linux 实机环境。真机运行需要已配置的机械臂、CAN 接口、深度相机及其 SDK，以及运动学和视觉依赖。不同机器的 Python、系统库和设备权限可能不同。

```bash
git clone https://github.com/Yang-Ci/reBot_RS_Camera-Follow.git
cd reBot_RS_Camera-Follow
```

安装离线测试依赖：

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-test.txt
```

真机程序使用 `.venv-arm`，参考环境为 Python 3.10，并需要 `requirements.txt` 中的依赖以及可用的相机 SDK、Pinocchio 和 motorbridge。可在满足系统依赖的机器上创建环境：

```bash
python3.10 -m venv .venv-arm
.venv-arm/bin/python -m pip install -r requirements.txt
```

机械臂控制库、RS URDF、网页模型和浏览器手部识别资源均包含在本仓库中，无需克隆其他项目或设置资源路径。Python 依赖和相机 SDK 仍需按上面的说明安装。资源来源见 [资源说明](assets/README.md)。

可选的 ROS 标定客户端需要现有 ROS 控制器及其消息接口；使用该模式时，将 `REBOT_ROS_ENV` 指向已配置的 ROS 环境 `setup.bash`。普通跟随和网页功能不依赖 ROS。

**项目不附带 HOME。首次使用请先在控制台保存自己的起点。** 未设置或未选择有效的 HOME 时，真机无法初始化。相机预览和首次示教不需要已有的 HOME。连接真机前，应检查 CAN、关节零位、手眼标定、夹爪配置和工作空间。

机械臂校准到固定零点后，只需设置起始位置 HOME。默认六轴模型偏移均为 0°。HOME 记录 J1–J6 的绝对电机角，初始化和边界退回都以它为目标。退出时各电机回到 0°。可用 `python3 tools/check_home.py` 离线查看 HOME 和软限位。详见 [HOME、零点与退出回零](docs/home-and-zero.md)。

## 启动网页

```bash
python3 web/server.py
```

打开 <http://127.0.0.1:8765>。网页本身可以在不连接机械臂时打开。选择已连接的 Gemini 2、Gemini 305、Gemini 336 或 D435i 并打开相机后，可先检查画面，再选择速度、夹爪模式和参数。选择会同步切换对应相机模型与控制配置。各相机默认使用对应 URDF 的名义位姿，无需手眼文件；位姿应与实际安装一致，运动方向须先低速核对。Gemini 305 使用居中平视支架的 CAD 名义位姿。

使用固定电脑摄像头控制实机时，请选“真机控制 → 选择相机 → 电脑摄像头”。用 R 启动相对平面跟随，捏合控制夹爪，空格暂停。“电脑摄像头模拟”仍只操作模型。操作步骤和限幅见[电脑摄像头真机说明](web/README.md#用电脑摄像头控制真机)。

D435i 和电脑摄像头的真机跟随都使用[手掌跟随圈](web/README.md#手掌跟随圈)。刚越过蓝色 3° 外圈时确认约 0.25 秒，偏角达到 5° 时可通过连续 3 帧同向测量提前起步。回到绿色 0.75° 内圈时减速停稳，停稳后仍可用捏合控制夹爪。

两种真机跟随模式下，画面清空后再出现一只手，会重新定位这只手。**连续 5 秒未检测到手将自动回零、失能并退出**。倒计时结束前按空格暂停可以取消。回零后需要重新初始化。

D435i 彩色跟随默认距离为 50 cm。初始化前可选 35、40、45、50 cm，网页会显示估算可见范围和有效掌心深度。详见 [D435i 跟随距离与速度](web/README.md#d435i-跟随距离与速度)。

首次进入“起始位置 HOME”时表单自动展开。填写名称和六轴绝对角（度），点击“保存 HOME”。网页会选中新起点并记住选择。也可以通过重力示教设置。重力示教会使能电机，需扶持机械臂并准备硬件急停，尚未完成本项目实机验收。个人数据仅保存在本机，详见[网页说明](web/README.md)。

点击“初始化真机”会使能机械臂并移动到 HOME；到位后按 `R`、点击“开始跟随”，或持续张开手掌 2 秒开始。空格暂停；`Q` / `Esc` 请求退出并回零。初始化、退出和回零都可能产生真实运动，紧急情况使用硬件急停。

网页预设随相机切换。D435i 默认高速档的末端速度上限为 0.70 m/s，低速、标准、快速档分别为 0.10、0.30、0.40 m/s。Gemini 336 低速验证使用增益 1.5 / 1.5、末端速度上限 0.10 m/s，中速验证使用增益 1.9 / 1.9、速度上限 0.25 m/s。参数可在初始化前调整，具体设置和操作见[网页说明](web/README.md)。

仅进行 Gemini 336 视觉预览、不连接机械臂：

```bash
.venv-arm/bin/python palm_follow_grasp.py --camera gemini336 --no-arm
```

D435i 使用、手眼标定和更详细的控制说明见[技术手册](docs/技术手册.md)与[定稿技术文档](docs/B601手掌跟随系统_定稿技术文档.md)。历史文档中的参数应以当前配置和代码为准。

## 配置文件与命令参数

| 文件 | 作用 |
| --- | --- |
| [`config/follow.yaml`](config/follow.yaml) | 跟随距离、增益、速度、滤波、工作空间与日志参数 |
| [`config/follow_d435i.yaml`](config/follow_d435i.yaml) | D435i 彩色跟随默认距离、高速档和动态响应上限 |
| [`config/follow_gemini336.yaml`](config/follow_gemini336.yaml) | 默认 Gemini 336 运行时叠加的稳定参数 |
| [`config/grasp.yaml`](config/grasp.yaml) | 捏合距离、夹爪开合、滤波和运动中保持设置 |
| `config/home_profiles/` | 网页首次保存时创建。命令行用 `--home-file` 指定自己的 JSON 文件 |
| `config/home_pose.json` | 键盘示教或 ROS 工具生成的本机起点，未指定 `--home-file` 时读取 |
| [`config/joint_offset.json`](config/joint_offset.json) | 六轴模型偏移默认均为 0°，仅用于模型计算。本机优先使用 `config/joint_offset.local.json` |
| `config/follow_v*_fallback.yaml` | 保留的历史参数配置，可用于对照 |

默认读取 `follow.yaml`；选择 Gemini 336 且未指定自定义跟随配置时，再叠加 `follow_gemini336.yaml`。命令行参数可覆盖对应运行参数；网页选择速度档位或填写增益、速度只影响本次启动，不写入 YAML。

```bash
# 仅识别 Gemini 336 画面，不连接机械臂
.venv-arm/bin/python palm_follow_grasp.py --camera gemini336 --no-arm

# 查看可用参数
.venv-arm/bin/python palm_follow_grasp.py --help
```

常用参数包括 `--camera`、`--distance`、`--gain`、`--gain-x`、`--max-vel`、`--fps` 和 `--follow-cfg`。`--no-arm` 只运行视觉；`--no-gripper` 关闭捏合控制；`--no-follow` 用于仅夹爪模式。后两种模式仍会连接机械臂，启动前应先检查设备和工作空间。

网页和命令行共用检测后端。Gemini 305 在 Linux x86_64 上有可读写的渲染设备时默认使用 `auto`，先尝试 GPU，创建检测器或空帧预热失败则回退 CPU。Jetson 和其他相机默认使用 CPU。可用 `--detector-backend cpu` 强制 CPU，或用 `--detector-backend gpu` 强制 GPU 并在初始化失败时报错。命令行优先于环境变量 `REBOT_DETECTOR_BACKEND`。Jetson 使用 GPU 需要支持 GPU 的 MediaPipe 构建与配套动态库。

Gemini 305 每个处理帧都执行全图双手检测和身份判断。支持混合架构的 Linux 主机上，GPU 推理优先使用当前允许的性能核。无窗口模式由相机到帧节奏驱动，目标发布后才提交预览。手部帧 CSV 中的 `backend` 是实际后端，`vision_fps` 是近一秒完成的推理次数折算的帧率，含未识别到手的帧。`grab_ms` 包含等帧与解码，`detect_ms` 包含推理和身份选择，`post_ms` 从检测完成计到取得目标发布锁。用 `hand_source` 区分实测、光流桥接和无目标。

离线测速可将 [MediaPipe 测试样图](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/test/vision/hand_landmarker_test.py) 中的 `thumb_up.jpg`、`victory.jpg`、`right_hands.jpg` 放入同一目录，运行 `.venv-arm/bin/python tools/benchmark_vision_offline.py 样图目录 --preview --frames 600`。加 `--legacy` 可模拟旧的 CPU 后端和每帧 5 ms 等待。工具使用移动样图、JPEG 解码和固定 40 cm 深度，模拟 60 FPS 取最新帧，统计从计划到帧到发布记录的延迟。相机曝光、USB 传输和伺服响应需要另行实测。

### 夹爪回零与 J5 反馈

启动和边界退回使用所选六轴 HOME。退出时七个电机分别回到 0°。普通回零六轴峰值 30°/s，实测起点有效时 J7 单独限速 90°/s。高温或起点回退时夹爪沿用保守限速。只在七轴实际反馈全部满足角度、速度和摆幅要求并持续稳定 0.3 秒后确认到位。普通回零超时可能进入带电保护复查。残差、故障、温度保护或失能调用失败时不保存示教姿态。详见[回零状态与参数](docs/home-and-zero.md#退出和保护状态)。

普通启动与边界返回 HOME 都要求 J5 实测偏差不超过 2°。跟随或边界回程中，J5 偏差达到 20° 或持续至少 150 ms 达到 10° 时锁定暂停。持续偏差判断使用间隔不超过 60 ms 的不同反馈样本。收到有效的 J5 非零故障码也会锁定暂停。锁定后，本次运行中不能通过按键、网页或手势恢复。锁定暂停时电机仍可能带电，退出流程仍会产生回零运动。

Gemini 305 的 SDK 缓存采样模式在伺服 CSV 记录 `j5_fault_code`、`j5_status_code`、`j5_torque_nm` 和 `j5_mos_c`。这些值来自 MotorBridge 的缓存，缺失时留空。故障触发时也请保留控制台日志。若出现保持力消失或角度失控，请停止使用并请设备维护人员检查，避免通过重新校零或增大增益掩盖故障。

### Gemini 305 掌心跟随

默认配置取消基座 Y 负方向原有的 −12 cm 单独限位，该方向由水平半径 42 cm 约束。原先受限的区域可能进入运动范围，使用前需确认实际安装、线缆和周边净空。普通边缘仅削减向外的速度分量，不触发返回 HOME。按指令与反馈两组位置检查边界，超出工作区 5 cm 时保持并暂停。向下接近桌面时仍走原有的桌面保护流程。

默认跟随距离 40 cm。Gemini 305 默认跟随和独立网页预览均请求 848×480、60 FPS 的彩色流与硬件对齐深度流。若相机不支持该组合，初始化会报错，不会静默切换到其他分辨率。选择 30 FPS 跟随仍使用原有的 640×480 请求。普通跟随默认使用视线与深度 EKF。

**单手直接跟随。** 已开启跟随时，只要检测到一只手且掌心三维位置有有效实测值，当前帧就采用这只手。换手、遮挡后重新出现、双手变成单手都不要求匹配之前的左右手、掌纹、掌宽或运动轨迹。画面中仅剩另一人的手时也会跟随它。光流、冻结深度和过期帧不能接管目标。手动暂停或设备故障暂停时，显示一只手不会重新启动跟随。

新目标从当前掌心位置开始跟随，清除旧目标的速度、静止锁存和捏合样本。换手时从第一帧开始纠偏，控制增益在约 0.2 秒内平滑升高。开启夹爪联动时，夹爪仍需采集新目标的捏合样本。伺服 CSV 的 `identity_decision=solo_acquired` 表示单手接管或重新建立跟踪，`identity_age_ms` 记录距上次采纳实测掌心的时间。

**单手在死区外持续跟随。** 跟随已开启、单手深度实测有效、观测未过期且机械臂允许运动时，即使手掌停住或移动很慢，也会继续修正左右、上下和距离误差。Gemini 305 已取消静止关节保持，旧的命令行参数和网页设置不会重新开启它。手掌停住后，机械臂可能还会继续向目标靠近。

位置死区使用滤波后的三维误差。默认误差小于 3 cm 进入死区，超过 5 cm 退出。3–5 cm 之间沿用上一个状态，避免在边缘反复启停。已确认的连续横移仍能穿过中心。手掌停稳并在死区内停止纠偏时，网页显示“死区内防抖”。伺服 CSV 中的 `solo_follow` 和 `in_deadband` 分别记录有效单手跟随和位置死区状态。丢手、深度异常、反馈异常和机械臂安全限制仍可能使运动减速、保持或暂停。

**多手仍会区分目标。** 检测到两只手时，即使只有一只有效深度，也按双手处理。可以区分时继续跟随当前目标，重叠或无法区分时保持机械臂和夹爪。只剩一只有效实测手掌时立即解除身份保持。网页会区分等待单手、手掌丢失、等待深度和等待关节反馈。

默认开启的 `reversal_fast_response` 对已确认的单手连续横移使用最近两段实测位移，减少滤波造成的换向延迟。第一帧反向观测只抑制原方向的预测，方向连续后才加入新速度。如果腕部相机正在追近掌心，而拍摄时的关节反馈表明掌心在基座坐标系内几乎没动，控制器会在即将反向时撤掉误判的横向速度前馈，死区外继续纠偏。多手冲突、目标拒绝、光流桥接或冻结深度会清除这段运动历史。伺服 CSV 的 `lateral_weight` 和 `lateral_reversing` 分别记录横向修正权重和反向观测标记。

Gemini 305 使用默认 EKF 时，控制器用拍摄时刻的关节反馈估算掌心在基座坐标系中的位置。848×480、60 FPS 使用主机到帧时间时，默认按本机日志估计的 40 ms 传输延迟向前查找位姿。可在 `config/follow_gemini305.yaml` 中将 `palm_stop_transport_ms` 设为 0 关闭该补偿。该值仅用于停手与慢移判断，不改变观测超时。

开启快速换向响应时，控制器会用最近 0.4 秒内至少 8 个有效单手观测估计横向和纵向的持续慢移。连续确认方向一致后，即使瞬时速度较低，也可穿过画面中心继续跟随。重复帧不参与计数，丢帧、换手或深度冻结会清除慢移证据。伺服 CSV 的 `palm_moving_xy` 标记这一路判断。

快速停手沿用短时判断，缓慢停手可用 250–320 ms 内至少 6 次实测确认。判稳后，掌心相对固定停手点的容差为横向 18 mm、深度 25 mm，组合位移按椭球判断。连续两段明显同向的快速横移，或沿已确认的慢移方向离开停手点超过 12 mm 并通过连续位移检查时，可提前恢复速度前馈。单帧跳点不能触发快速恢复，换手或身份不明时丢弃旧的停手点。有效单手的 `palm_stopped=1` 会关闭速度前馈和额外预测，仍保留死区外的位置纠偏。`stationary_joint_hold` 记录实际关节保持状态，深度或身份保护仍可触发保持。

掌心滤波器使用离线 Adam 拟合的截止频率 4 Hz 和全响应速度 0.27 m/s。原始观测和滤波后的位置分别记录在伺服 CSV 的 `obs_x/y/z` 和 `palm_input_x/y/z` 列。

## 标定与诊断工具

| 工具 | 用途 |
| --- | --- |
| [`tools/check_home.py`](tools/check_home.py) | 只读检查 HOME 绝对角和软限位 |
| [`tools/teach_home.py`](tools/teach_home.py) | 键盘示教，正常回零后保存本机 HOME |
| [`tools/auto_calibrate_camera.py`](tools/auto_calibrate_camera.py) | Gemini 2、Gemini 336 和 D435i / D430i 标记预览与手眼标定 |
| [`tools/gripper_j7_calibrate.py`](tools/gripper_j7_calibrate.py) | J7 夹爪开合标定 |
| [`tools/analyze_servo_log.py`](tools/analyze_servo_log.py) | 分析伺服诊断日志 |
| [`tools/run_regression.py`](tools/run_regression.py) | 顺序运行假设备回归 |

Gemini 2、D435i、Gemini 305 和 Gemini 336 默认使用各自 URDF 的名义相机位姿，无需手眼标定文件。Gemini 2、D435i 与 Gemini 336 使用对应的平视版模型；D435i 根据当前彩色或红外图像选择光学坐标。URDF 位姿须与实际支架和相机安装一致；它不计算关节零位，运动学使用当前本机零位修正。通用手眼标定工具是可选诊断工具，`--run` 会使能并移动机械臂；已有结果不会被覆盖。

```bash
# 只查看标记画面，不连接机械臂；型号也可选 gemini336 或 d435i
.venv-arm/bin/python tools/auto_calibrate_camera.py --camera gemini2 --preview

# 查看完整选项（--run 会驱动机械臂）
.venv-arm/bin/python tools/auto_calibrate_camera.py --help
```

部分标定命令会连接或驱动机械臂；运行前先阅读工具帮助和[技术手册](docs/技术手册.md)，确认现场条件。控制程序及诊断日志默认保存在本地 `logs/`，不会提交到仓库。

## 跟随与安全

短时手掌丢失按原跟随逻辑做有限外推，较长时间丢失时保持；重新识别后可能自动继续。深度丢失使用原有深度冻结与超时处理。Gemini 336 桌面跟随保留关节反馈和桌面高度软件保护，详细条件见[网页说明](web/README.md)。

这些保护依赖模型、标定和反馈，不能代替碰撞检测或硬件急停，也不能保证 HOME、回零、夹持物和整条机械臂的安全。首次运行或更换硬件后，应清空工作区、确认急停可用，并从低速开始验证。

## 测试

不连接真实机械臂的核心回归：

```bash
.venv/bin/python tools/run_regression.py
```

包含 Node.js 浏览器策略测试的扩展回归：

```bash
.venv/bin/python tools/run_regression.py --extended
```

这些测试使用假设备，不能替代现场安装、相机标定和低速实机验证。日志保存在本地 `logs/`，默认不提交到仓库。

### Gemini 305 回放与 Jetson 更新

在仓库根目录运行以下离线验收。三段 CSV 保存了候选掌心与有效深度。测试覆盖单手换手、双手重叠、遮挡恢复和人工替换的手掌，检查可用单手的首帧是否接管。静止测试覆盖 0.35 m 和 0.65 m，每个距离 31 组噪声，阈值为横向标准差 1.5 mm。

```sh
PYTHONPATH=tests:. python -m unittest test_palm_replay test_servo_components
python tools/run_regression.py --extended
```

发布前以设备上已部署的提交为基线生成增量包，在 Jetson 空闲时安装。首次采用该入口时从上次部署记录取得基线；后续可在网页初始化区看到设备版本。将安装脚本复制到临时目录，以便回退到较早版本。

```sh
python tools/deploy_jetson.py package --base "$installed_commit" --revision "$tested_commit" /tmp/rebot-update.tgz
scp tools/deploy_jetson.py /tmp/rebot-update.tgz "$jetson":/tmp/
ssh "$jetson" 'python3 /tmp/deploy_jetson.py install /tmp/rebot-update.tgz'
```

安装程序核对旧文件和包内文件的 SHA-256，备份到设备的 `~/.local/state/rebot-follow/backups/`，运行离线测试并检查网页服务。安装或检查失败会恢复旧文件。要主动回退，用当前提交作 `--base`、上一版本作 `--revision` 生成反向包，再执行相同的安装命令。
