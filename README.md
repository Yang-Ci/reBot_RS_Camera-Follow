# reBot B601-RS 手掌跟随与夹爪控制

用手掌引导机械臂，捏合手指控制夹爪。D435i 和 Gemini 支持三维跟随，固定电脑摄像头支持平面跟随。

| 浅色模式 | 深色模式 |
| :---: | :---: |
| [![浅色控制台，搭载 RealSense D435i 和标准夹爪的 B601-RS](docs/images/b601-console-light.jpg)](docs/images/b601-console-light.jpg) | [![深色控制台，搭载 RealSense D435i 和标准夹爪的 B601-RS](docs/images/b601-console-dark.jpg)](docs/images/b601-console-dark.jpg) |

图中为 **RealSense D435i** 与标准夹爪的离线演示，目标距离 50 cm，跟随速度上限 70 cm/s。[查看相机与支架近景](web/README.md#d435i-腕部视角)

## 控制架构

```mermaid
flowchart LR
    UI["网页控制台"] -->|模拟| Camera["电脑摄像头"] --> Browser["MediaPipe 手势识别"] --> Model["Three.js 模型"]
    UI <-->|真机| Server["本机 Python 服务"] <--> Control["手掌识别与运动控制"] <-->|CAN| Arm["机械臂与夹爪"]
```

[网页控制台](web/) · [主程序](palm_follow_grasp.py) · [视觉识别](robot_follow/perception/) · [运动控制](robot_follow/control/) · [硬件接口](robot_follow/hardware/) · [参数配置](config/)

## 快速启动

在 Linux 上使用 Python 3.10，无需 ROS。首次执行全部命令，以后在项目目录执行最后一行即可。

```bash
git clone https://github.com/Yang-Ci/reBot_RS_Camera-Follow.git
cd reBot_RS_Camera-Follow
python3.10 -m venv .venv-arm
.venv-arm/bin/python -m pip install PyYAML
.venv-arm/bin/python web/server.py
```

打开 [http://127.0.0.1:8765](http://127.0.0.1:8765)，选择 **电脑摄像头模拟 → 开启摄像头** 并授权，无需机械臂即可体验。

### 连接真机

关闭模拟摄像头，在项目目录安装真机依赖后重启网页服务。

```bash
.venv-arm/bin/python -m pip install -r requirements.txt
.venv-arm/bin/python -m pip install 'pyrealsense2>=2.54'  # 仅 D435i 需要
```

1. 检查供电、[CAN 配置](vendor/rebot_control/README_zh.md)和硬件急停。在 **真机控制** 中选择相机，打开 **起始位置**，保存并选中本机的 [HOME](docs/home-and-zero.md)。
2. 选择夹爪 **保持** 或 **捏合**，核对速度上限，清空工作区和回零路径。勾选确认项，点击 **初始化真机** 移至 HOME。
3. 到位后按 `R` 开始跟随，按空格暂停。移除夹持物后按 `Q` 退出，等待机械臂和夹爪回零、失能。

> 暂停时电机仍可能带电。紧急情况请使用硬件急停。

[控制台指南](web/README.md) · [相机参数](docs/reference.md#选择跟随方式) · [故障排查](docs/reference.md#排查问题) · [资源与许可](assets/README.md)
