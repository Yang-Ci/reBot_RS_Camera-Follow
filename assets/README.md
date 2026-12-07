# 集成资源及来源

本目录和 `vendor/` 包含运行所需的项目内资源，不要求额外克隆源码仓库。

- `robot/description/urdf/ReBot_Arm_RS.urdf`：控制与重力计算模型，采用官方实测的 RS 连杆和夹爪质量属性。本地网格路径为 `meshes_rs/`。末端额外固定了 0.150 kg 试验载荷 `wrist_camera_payload`，质心取 Gemini 305 名义机身几何中心，惯量按均匀方盒估算。此模型的载荷固定，不随网页切换相机；真实支架质量与组合质心尚未测量。[官方 URDF（131dcf2）](https://github.com/Seeed-Projects/reBotArm_control_py/blob/131dcf2c252802be54903e3f14c3222e16ce4125/urdf/RS/urdf/ReBot_Arm_RS.urdf)
- `robot/description/urdf/ReBot_Arm_RS_visual.urdf` 和 `robot/description/meshes_rs/`：网页模型，来自 Yang-Ci/ReBot_Arm_DigitalTwin_RS，提交 `68ff6e45701ebee5d580066260700f907457423f`。
- `robot/description/meshes_rs/soft_gripper_*.STL`：网页柔性夹爪的安装座与夹指，来自 Yang-Ci/reBot-DevArm，提交 `f33fa5feb56ef16ee292ff6db28d9aff9e1d8d0c`，CERN-OHL-W-2.0。原始 STEP、坐标转换、校验值及许可证见 [`../models/soft_gripper/`](../models/soft_gripper/README.md)。
- `wrist-cameras/`：Gemini 2 模型、参考 URDF 及其来源信息；详细来源见 `source.json`，相关许可证位于 `licenses/`。
- `../vendor/rebot_control/`：LAN-GER/rebot_control 控制器和配置，提交 `a901ec109ad99d7140c9b2110c618f54a9107ae9`。
- `../web/lib/mediapipe/`：Google `@mediapipe/tasks-vision` 1.0.1 浏览器运行资源，Apache-2.0，许可证在该目录中。

控制器和 RS 模型的上述源仓库中未找到明确的许可证文件；发布或再分发前应确认权利和授权。网页资源仅用于可视化，实际运动仍依赖真机配置、安装和安全检查。
