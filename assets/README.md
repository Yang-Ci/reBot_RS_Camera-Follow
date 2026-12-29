# 集成资源及来源

本目录和 `vendor/` 包含运行所需的项目内资源，不要求额外克隆源码仓库。

- `robot/description/urdf/ReBot_Arm_RS.urdf`：控制与重力计算模型，采用官方实测的 RS 连杆和夹爪质量属性。本地网格路径为 `meshes_rs/`。末端额外固定了 0.150 kg 试验载荷 `wrist_camera_payload`，质心取 Gemini 305 名义机身几何中心，惯量按均匀方盒估算。此模型的载荷固定，不随网页切换相机；真实支架质量与组合质心尚未测量。[官方 URDF（131dcf2）](https://github.com/Seeed-Projects/reBotArm_control_py/blob/131dcf2c252802be54903e3f14c3222e16ce4125/urdf/RS/urdf/ReBot_Arm_RS.urdf)
- [`robot/description/rs-step/`](robot/description/rs-step/README.md) 为网页机械臂，来自 [Seeed-Projects/reBot-DevArm 的 RS 目录](https://github.com/Seeed-Projects/reBot-DevArm/tree/fac6d7361322af4407b4b1953692d42c4ba87d6d/Rebot_Arm_description/RS)，固定至 `fac6d73`。柔性夹爪和标准夹爪共用滑块、齿条和联动小齿轮。网格、校验文件和许可证随项目提供。
- [`robot/description/rs-cameras/`](robot/description/rs-cameras/README.md) 为同版本 D435i 和 Gemini 2 的机身、前窗、镜片与贴图资源。只更新外观，仍由本项目的平视支架 URDF 放置相机。
- `robot/description/urdf/ReBot_Arm_RS_visual.urdf` 和 `robot/description/meshes_rs/` 中的旧版机械臂模型来自 Yang-Ci/ReBot_Arm_DigitalTwin_RS，提交 `68ff6e45701ebee5d580066260700f907457423f`。网页切换夹爪时不再加载旧版整臂。
- `robot/description/meshes_rs/soft_gripper_*.STL`：网页柔性夹爪的安装座与夹指，来自 Yang-Ci/reBot-DevArm，提交 `f33fa5feb56ef16ee292ff6db28d9aff9e1d8d0c`，CERN-OHL-W-2.0。原始 STEP、坐标转换、校验值及许可证见 [`../models/soft_gripper/`](../models/soft_gripper/README.md)。
- `wrist-cameras/`：Gemini 2 模型、参考 URDF 及其来源信息；详细来源见 `source.json`，相关许可证位于 `licenses/`。
- `../vendor/rebot_control/`：LAN-GER/rebot_control 控制器和配置，提交 `a901ec109ad99d7140c9b2110c618f54a9107ae9`。
- `../web/lib/mediapipe/`：Google `@mediapipe/tasks-vision` 1.0.1 浏览器运行资源，Apache-2.0，许可证在该目录中。

旧版控制器和旧版 RS 网页模型的来源记录未附明确许可证；发布或再分发前应确认权利和授权。网页资源仅用于可视化，实际运动仍依赖真机配置、安装和安全检查。
