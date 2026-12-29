# reBot B601-RS 手掌跟随与夹爪控制

用手掌移动机械臂末端，用拇指和食指的捏合控制夹爪。腕部深度相机支持左右、上下和前后跟随，固定电脑摄像头支持相对平面跟随。没有机械臂也可以在浏览器里操作三维模型。

[首次安装](#首次安装) · [快速启动](#快速启动) · [连接真机](#连接真机) · [D435i 参数](#d435i-参数) · [三维模型](#三维模型) · [控制台指南](web/README.md) · [HOME 与回零](docs/home-and-zero.md) · [排查问题](#排查问题)

| 浅色模式 | 深色模式 |
| :---: | :---: |
| [![浅色控制台，搭载 RealSense D435i 和标准夹爪的 B601-RS](docs/images/b601-console-light.jpg)](docs/images/b601-console-light.jpg) | [![深色控制台，搭载 RealSense D435i 和标准夹爪的 B601-RS](docs/images/b601-console-dark.jpg)](docs/images/b601-console-dark.jpg) |

夹爪上方是 **RealSense D435i**，可查看[相机与支架近景](web/README.md#d435i-腕部视角)。两张截图均为离线演示，使用标准夹爪，目标距离为 50 cm，跟随速度上限为 70 cm/s。点击图片可查看大图。首次连接真机前，请在自己的设备上设置 HOME 并核对速度上限。

| 想做什么 | 入口 | 机械臂动作 |
| --- | --- | --- |
| 用电脑摄像头试手势 | 网页 → 电脑摄像头模拟 | 仅驱动网页模型 |
| 核对相机画面和安装方向 | 真机控制 → 选择相机 → 打开摄像头 | 独立预览不使能电机 |
| 检查手掌识别与捏合映射 | [命令行纯视觉模式](#命令行纯视觉模式) | `--no-arm` 不连接机械臂 |
| 用 D435i 或 Gemini 跟随掌心 | 真机控制 → 选择腕部相机 | 初始化移动到 HOME，跟随时调整末端三维位置 |
| 用固定电脑摄像头控制真机 | 真机控制 → 电脑摄像头 | 初始化移动到 HOME，跟随时在基座 Y/Z 平面移动 |

> **真机提示**　初始化、重力示教和退出回零都可能产生真实运动。空格用于暂停跟随，`Q` / `Esc` 会请求回零。紧急情况请使用硬件急停。

## 快速启动

新电脑请先完成[首次安装](#首次安装)。已安装依赖且项目位于用户主目录时，在第一个终端启动本机服务。

```bash
cd "$HOME/reBot_RS_Camera-Follow"
.venv-arm/bin/python web/server.py
```

在第二个终端打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)。

```bash
xdg-open http://127.0.0.1:8765
```

首次使用可以先选 **电脑摄像头模拟**，点击 **开启摄像头** 并授权。让一只手停在画面中，左右、上下移动，捏合时观察虚拟夹爪。点击 **重新定位** 可把当前掌心和模型位置设为新起点。切换到真机前先关闭模拟摄像头。

### 首次安装

项目面向 Linux，推荐使用 Python 3.10。控制器源码、机械臂模型、浏览器渲染库和手部识别模型已随仓库提供。普通跟随无需 ROS。

```bash
cd "$HOME"
git clone https://github.com/Yang-Ci/reBot_RS_Camera-Follow.git
cd reBot_RS_Camera-Follow
python3.10 -m venv .venv-arm
.venv-arm/bin/python -m pip install PyYAML
```

只体验网页模拟时，完成上面的步骤即可启动服务。浏览器需支持 WebGL、WebAssembly、Worker 和摄像头访问。模拟模式在本机浏览器识别手势，采用二维映射，不能验证真机运动路径。

**使用真机**时，继续在仓库根目录安装视觉、运动学、电机和 Orbbec SDK 依赖。网页服务使用项目内的 `.venv-arm/bin/python` 启动设备进程。

```bash
.venv-arm/bin/python -m pip install -r requirements.txt
```

**使用 RealSense D435i 真机**时，额外安装 RealSense Python SDK。

```bash
.venv-arm/bin/python -m pip install 'pyrealsense2>=2.54'
```

[requirements-d435i.txt](requirements-d435i.txt) 供独立的 D435i 纯视觉环境使用，包含单独的 NumPy 和 JAX 版本约束。真机环境请按上面的步骤安装。相机的 USB 访问权限、CAN 接口和电机设置需按本机配置，参见[控制器说明](vendor/rebot_control/README_zh.md)。

## 三维模型

网页使用 [Seeed 的 B601-RS 官方模型](https://github.com/Seeed-Projects/reBot-DevArm/tree/fac6d7361322af4407b4b1953692d42c4ba87d6d/Rebot_Arm_description/RS)，默认显示标准夹爪。本仓库收录了 2026 年 12 月 28 日的 `fac6d73` 版本，包含 42 个分色网格、修正的连杆侧板和随双指开合转动的小齿轮。首次打开时从本机加载，无需另行下载。

- **查看装配**　选择立体、正视、侧视、俯视或[腕部近景](web/README.md#d435i-腕部视角)。拖动或用方向键旋转，滚轮或双指缩放。点“网格”显示地面参考线，“重置”恢复立体视角。桌面端待机时可点“隐藏面板”扩大模型视野。
- **预览夹爪**　在真机程序未启动且没有在线数据时，拖动“模型开度”观察两指和齿轮。在“模型预览”中可切换标准夹爪和[柔性夹爪](models/soft_gripper/README.md)。两种外观共用同一套机械臂、滑块、齿条和齿轮。两个控件都只影响网页。
- **核对画面**　未检测到相机时，待机模型默认展示 D435i 和支架，跟随参数保持隐藏。在“设备与跟随”选择腕部相机后，模型会切换为对应型号。选择电脑摄像头时不挂载腕部相机。打开预览后可点“放大画面”，再点“返回模型”。
- **区分数据来源**　关节位置旁会标明 HOME 预览、实际反馈、指令或模型估算。首次打开还没有 HOME 时，网页展示示例姿态并隐藏空白的关节读数，示例不会写入 HOME。运行中的夹爪开度显示控制目标，不能用于测量实物夹缝。

真机继续使用[原控制模型](assets/robot/description/urdf/ReBot_Arm_RS.urdf)和本项目的平视支架位姿。网页模型的关节原点和载荷与控制模型有差异，不能用它判定碰撞或替代手眼标定。详见[模型来源与校验](assets/robot/description/rs-step/README.md)和[相机外观说明](assets/robot/description/rs-cameras/README.md)。

## 连接真机

1. **检查设备。** 确认机械臂零点、夹爪行程、相机朝向、供电和 CAN，关闭其他占用相机或控制同一组电机的程序。清空工作区及 HOME、回零路径，检查线缆余量和硬件急停。
2. **预览相机。** 在“真机控制 → 设备与跟随”选择实际连接的设备并打开摄像头。独立预览用于看取景和遮挡。要在连接机械臂前测试手掌识别，请用下方的纯视觉命令。
3. **保存起点。** 打开“起始位置”，为 HOME 命名。在“手动输入六轴绝对角”中填写已核实的 J1–J6 绝对电机角（度），保存并选中。手动保存不会使能机械臂。预览 HOME 和电机零位后，切回 HOME 预览。仓库不附带可直接运行的 HOME。
4. **核对速度和夹爪。** 返回“设备与跟随”。网页按相机显示一个跟随速度上限。D435i 和 Gemini 305 为 70 cm/s，Gemini 2 和 Gemini 336 为 25 cm/s，电脑摄像头为 10 cm/s。选择夹爪“保持”或“捏合”。请核实现场允许的速度，首次使用建议先保持夹爪当前位置。
5. **初始化。** 再次确认路径、净空和急停，勾选确认项，点击“初始化真机”。电机会使能，机械臂将移动到选中的 HOME。等到位后再开始跟随，先做小幅移动核对方向。
6. **结束。** 先暂停，确保回零路径畅通并移除夹持物，再请求退出。等回零和失能流程结束后再关闭服务或更换设备。

| 在前台网页操作 | 效果 |
| --- | --- |
| `R` 或“开始跟随” | 启动或恢复跟随。腕部深度相机首次到位后也可持续张开手掌 2 秒启动 |
| 空格或“暂停跟随” | 停止跟随并取消无手回零倒计时，电机可能仍带电 |
| `Q` / `Esc` 或“退出并回零” | 请求退出，J1–J7 分别回到电机 0° 后失能。初始化期间的退出请求会延后执行 |

**HOME 与电机零位不同。** HOME 用于初始化和指定的边界退回。退出回零还会驱动夹爪 J7，即使跟随时选择了保持夹爪。网页保存的起点位于本机 `config/home_profiles/`，命令行需用 `--home-file` 指定对应的 JSON。省略该参数时只读取本机 `config/home_pose.json`。从旧版本更新前请备份自己的 HOME 和关节偏移配置。

```bash
# 只读核对已保存的绝对角和软限位，不连接 CAN
python3 tools/check_home.py
```

该检查无法验证实物零点、路径和碰撞风险。使用重力示教会使能电机，示教期间需全程扶持，详见[示教步骤与限制](web/README.md#起始位置-home)。若出现“保护复查”，电机可能仍带电，请参照[退出和保护状态](docs/home-and-zero.md#退出和保护状态)处理。

## 选择跟随方式

### D435i 参数

| 网页参数 | 默认值 | 可选项与含义 |
| --- | --- | --- |
| 彩色取流 | 848 × 480，30 FPS | 网页使用 CPU 识别，实际识别帧率取决于主机负载 |
| 相机到掌心距离 | 50 cm | 35、40、45、50 cm。增大距离可扩大掌心所在平面的覆盖范围，镜头视角不变 |
| 末端速度上限 | 70 cm/s | 网页只显示当前上限。实际速度受姿态、反馈、关节速度和工作区共同限制 |
| 跟随增益 | 水平 2.5，上下和前后 3.5 | 在“高级设置”中调整，仅用于本次初始化 |
| 启停圈 | 外圈 3°，内圈 0.75° | 以相机光轴为中心。停稳后只改变手与相机的距离不会触发起步 |

**如何跟手。** 视觉线程发布掌心位置和对齐深度，伺服线程以 200 Hz 为目标读取最新有效测量。掌心越过外圈后通常需确认约 0.25 秒。偏角达到 5°、连续至少 3 帧方向一致且跨度达到 65 ms 时可提前启动。初次建立深度参考需要 5 帧一致测量，符合条件的最后 3 帧可同时确认方向。回到内圈后减速停稳，仍可捏合控制夹爪。

**何时保持。** 目标不明确、深度无效或测量超过 120 ms 时保持位置。贴近桌面会限制向下速度。基座负 Y 方向受 42 cm 水平半径约束，向前伸得越远，剩余横向行程越短。详见[跟随距离与速度](web/README.md#d435i-跟随距离与速度)和[连续转向与停顿](web/README.md#d435i-连续转向和停顿)。

### 固定电脑摄像头

将摄像头固定在运行服务的电脑上。按 `R` 后让单手停稳，连续 3 帧确认起点。镜像画面向右对应基座 +Y，向上对应 +Z，X 目标保持不变。单目摄像头不测掌心深度，相对目标限制在起点 10 cm 内。网页显示的跟随速度上限为 10 cm/s。

丢手或多手时保持，重新确认单手后从当前位置重新定位。控制页切到后台或心跳中断会暂停该模式。详见[电脑摄像头真机操作](web/README.md#用电脑摄像头控制真机)。

> **D435i 和固定电脑摄像头真机模式**　在跟随期间，画面清空后再次出现唯一一只手时，程序会重新定位它。连续 5 秒的新鲜画面都未检测到手，将自动请求回零、失能并退出。倒计时中按空格可取消，回零后需重新初始化。多手、仍检测到手但深度无效、相机断帧均不等同于连续无手。

### Orbbec Gemini 系列

| 相机 | 取流与跟随特点 |
| --- | --- |
| Gemini 2 | 使用[通用配置](config/follow.yaml)和本机型的腕部光学位姿 |
| Gemini 305 | 默认 848 × 480、60 FPS、40 cm。使用视线与深度 EKF，三维误差小于 3 cm 进入死区，超过 5 cm 恢复纠偏 |
| Gemini 336 | 使用[独立覆盖项](config/follow_gemini336.yaml)。短时丢手可能有界外推，重新识别后可能自动继续 |

网页为 Gemini 305 填入 [D435i 配置](config/follow_d435i.yaml)中的跟随增益、水平增益和速度上限。距离、帧率、跟随算法与保护仍按 Gemini 305 处理。命令行启动时继续使用各自机型的配置。

Gemini 305 在跟随已开启且只剩一只有效实测手时，会直接接管这只手，即使它属于另一人。普通边缘限制向外运动，向下接近桌面时可能自动退回 HOME。不同机型的丢手、工作区和反馈策略有差异，请查看[控制台指南](web/README.md)。

## 命令行纯视觉模式

先关闭网页独立预览，避免争用摄像头。以下示例在安装好相应 SDK 的环境中执行，仅运行视觉处理。

```bash
.venv-arm/bin/python palm_follow_grasp.py --camera d435i --no-arm --detector-backend cpu
```

其他相机可将 `d435i` 改为 `gemini2`、`gemini305`、`gemini336` 或 `webcam`。电脑上连接多台普通摄像头时，可用 `.venv-arm/bin/python web/camera_preview_process.py --list` 查询 `uvc-` 开头的标识，再用 `--webcam-device` 指定。查看全部参数可执行 `.venv-arm/bin/python palm_follow_grasp.py --help`。

**保留 `--no-arm` 才是纯视觉模式。** 单独使用 `--no-gripper` 或 `--no-follow` 仍会连接机械臂。网页只管理由本页启动的控制程序，不能向手动启动的进程发送暂停命令。

## 排查问题

| 现象 | 优先检查 |
| --- | --- |
| 控制台打不开 | 确认服务终端仍在运行，使用同一台电脑访问 `127.0.0.1:8765`。若设置过 `PORT`，按终端打印的地址打开 |
| 真机列表没有相机 | 确认 `.venv-arm/bin/python` 存在且装有对应 SDK。检查 USB 和设备权限，关闭其他占用相机的程序，重新扫描设备 |
| 模拟模式没有画面 | 允许浏览器访问摄像头，关闭其他预览页，重新选择设备 |
| 初始化按钮不可用 | 核对已连接的相机、已选 HOME、速度参数和确认项。预览电机零位时需切回 HOME |
| 跟随暂停或频繁停顿 | 先看网页状态。用同一进程的 `hand_*.csv` 和 `servo_*.csv` 按 `frame_id` 对齐，区分丢手、多手、深度无效、旧帧和限速 |
| J5 故障或反馈异常 | 暂停使用并保留诊断日志。J5 故障锁定后本次运行无法恢复，需检查设备。退出请求仍可能触发回零 |

日志默认保存在本机 `logs/`，不会提交到 Git。D435i 彩色跟随和 Gemini 305 可记录逐帧检测日志。分析最新一份伺服日志时，可在仓库根目录运行以下只读命令。

```bash
log=$(find logs -maxdepth 1 -name 'servo_*.csv' -type f | sort | tail -n 1)
[ -n "$log" ] && python3 tools/analyze_servo_log.py "$log"
```

## 配置和开发

[主程序](palm_follow_grasp.py) 默认读取 [follow.yaml](config/follow.yaml)，再叠加 [D435i](config/follow_d435i.yaml)、[Gemini 305](config/follow_gemini305.yaml) 或 [Gemini 336](config/follow_gemini336.yaml) 对应配置。显式传入 `--follow-cfg` 会跳过默认机型叠加。夹爪映射见 [grasp.yaml](config/grasp.yaml)。本机 `config/joint_offset.local.json` 优先于[默认全零偏移](config/joint_offset.json)。

| 位置 | 内容 |
| --- | --- |
| [视觉处理](robot_follow/perception/) · [伺服控制](robot_follow/control/) | 掌心关联、深度处理、跟随圈、运动学和关节轨迹 |
| [运行时](robot_follow/runtime/) · [硬件接口](robot_follow/hardware/) | 设备启动、反馈、遥测、HOME 与相机会话 |
| [网页控制台](web/) · [控制器](vendor/rebot_control/) | 本机服务管理控制子进程，控制子进程通过 CAN 驱动电机 |
| [诊断与标定工具](tools/) · [测试](tests/) | [手眼标定](tools/auto_calibrate_camera.py)、[夹爪标定](tools/gripper_j7_calibrate.py)、[伺服日志分析](tools/analyze_servo_log.py) |

<details>
<summary>离线回归、视觉测速与 Jetson 更新</summary>

在独立虚拟环境中安装[离线依赖](requirements-test.txt)。扩展回归还需要 Node.js。这些检查使用假设备，无法验证现场安装、碰撞风险和真实反馈。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-test.txt
.venv/bin/python tools/run_regression.py
.venv/bin/python tools/run_regression.py --extended
```

[视觉测速工具](tools/benchmark_vision_offline.py) 可用 [MediaPipe 测试样图](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/python/test/vision/hand_landmarker_test.py) 离线分析取帧到发布的耗时。Gemini 305 在 Linux x86_64 且可访问渲染设备时默认尝试 GPU，失败回退 CPU。可用 `--detector-backend cpu` 指定后端。

[Jetson 增量部署工具](tools/deploy_jetson.py) 以已安装提交为基线生成更新包。先设置目标主机 `jetson`、设备当前提交 `installed_commit` 和待部署提交 `tested_commit`，等设备空闲后安装。回退时用设备当前版本作基线，指定旧提交为目标版本。

```bash
python3 tools/deploy_jetson.py package --base "$installed_commit" --revision "$tested_commit" /tmp/rebot-update.tgz
scp tools/deploy_jetson.py /tmp/rebot-update.tgz "$jetson":/tmp/
ssh "$jetson" 'python3 /tmp/deploy_jetson.py install /tmp/rebot-update.tgz'
```

可选的 [ROS 标定客户端](tools/ros_calibration_client.py) 使用 `REBOT_ROS_ENV` 指定现有环境的 `setup.bash`。标定命令可能驱动真机，使用前请先阅读工具说明。

</details>

## 模型与来源

腕部相机默认采用各自 URDF 的 CAD 名义位姿。即使共用支架，不同型号的光心也不同。更换支架、相机或夹爪后，请核对实物安装、运动方向和开合范围。网页模型仅供观察，关节数据可能来自反馈、指令或估算，夹爪显示目标指令。软件保护无法覆盖整臂、夹持物或全部回零路径。

- **Gemini 2 / Gemini 336 / D435i** 共用平视支架。[STEP](models/wrist_camera/gemini2-gemini336-d435i/Gemini2_Gemini336_D435i_Mount.step) · [STL](models/wrist_camera/gemini2-gemini336-d435i/Gemini2_Gemini336_D435i_Mount.stl) · [预览](models/wrist_camera/gemini2-gemini336-d435i/Gemini2_Gemini336_D435i_Mount_preview.png) · [尺寸与来源](models/wrist_camera/gemini2-gemini336-d435i/README.txt)
- **Gemini 305 / D405** 共用另一款支架。[STL](models/wrist_camera/meshes/Gemini305_D405_Mount.stl) · [预览](models/wrist_camera/gemini305-d405/Gemini305_D405_Mount_preview.png)。D405 为支架兼容型号，当前控制台未提供独立机型入口。
- [腕部相机模型](models/wrist_camera/README.md) · [柔性夹爪](models/soft_gripper/README.md) · [资源来源与许可](assets/README.md) · [技术手册](docs/技术手册.md) · [历史技术文档](docs/B601手掌跟随系统_定稿技术文档.md)

感谢 [Seeed Studio](https://github.com/Seeed-Projects/reBot-DevArm) 的机械臂和腕部相机模型、[TonyWeyyy / Rebot_B601_RS_CV_Control](https://github.com/TonyWeyyy/Rebot_B601_RS_CV_Control) 的实现思路、[LAN-GER / rebot_control](https://github.com/LAN-GER/rebot_control) 的控制器，以及 [Yang-Ci / ReBot_Arm_DigitalTwin_RS](https://github.com/Yang-Ci/ReBot_Arm_DigitalTwin_RS) 的数字孪生资源。
