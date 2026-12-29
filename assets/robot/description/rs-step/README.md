# B601-RS 网页显示模型

[Seeed-Projects/reBot-DevArm 的 RS 模型](https://github.com/Seeed-Projects/reBot-DevArm/tree/fac6d7361322af4407b4b1953692d42c4ba87d6d/Rebot_Arm_description/RS)与本项目使用相同的文件层级。此处收录 2026-12-28 发布的 [`fac6d73`](https://github.com/Seeed-Projects/reBot-DevArm/commit/fac6d7361322af4407b4b1953692d42c4ba87d6d) 中的 [URDF](urdf/ReBot_Arm_RS.urdf) 和它引用的 [42 个 STL](meshes/visual/)，共 62.3 MiB。文件内容保持原样。网页从 `gripper_end` 挂接选定的腕部相机。

## 关节与夹爪

六轴使用 `joint1` 至 `joint6`。两指分别沿各自的正轴移动，左右对称。单指行程为 0–50 mm，模型总开口为 0–100 mm。`pinion_joint` 通过 URDF 的 `mimic` 随 `gripper_joint1` 转动。小齿轮的几何角度不能用作 J7 电机反馈。网页夹爪开度仅作示意。

真机仍使用独立的[控制模型](../urdf/ReBot_Arm_RS.urdf)。两套模型的关节原点与末端载荷存在差异，网页视图不能用于标定或碰撞判断。

## 来源与校验

- 硬件设计 © 2026 深圳矽递科技股份有限公司（Seeed Studio）。[CERN-OHL-W-2.0 许可证](LICENSE)来自[上游仓库根目录](https://github.com/Seeed-Projects/reBot-DevArm/blob/fac6d7361322af4407b4b1953692d42c4ba87d6d/LICENSE)。
- [原始装配 STEP](https://github.com/Seeed-Projects/reBot-DevArm/blob/bb8561f5902a826d7fa5ba6424e7485aa3aa6aa8/hardware/reBot_B601_RS/reBot_B601_RS_v1.0_20260625.step)及[几何生成工具](https://github.com/Seeed-Projects/reBot-DevArm/tree/fac6d7361322af4407b4b1953692d42c4ba87d6d/Rebot_Arm_description/RS/tools)由上游维护。质量和惯量、关节参考系及模型沿革见[来源说明](https://github.com/Seeed-Projects/reBot-DevArm/blob/fac6d7361322af4407b4b1953692d42c4ba87d6d/Rebot_Arm_description/RS/THIRD_PARTY_MODELS.md)。
- Seeed 的[发布清单](https://github.com/Seeed-Projects/reBot-DevArm/blob/fac6d7361322af4407b4b1953692d42c4ba87d6d/Rebot_Arm_description/source.json)标注基线为 [Yang-Ci/ReBot_Arm_DigitalTwin_RS 的 `1bec88d`](https://github.com/Yang-Ci/ReBot_Arm_DigitalTwin_RS/tree/1bec88decc5bf7e28d5449b03805e5b4f39e6d5b)。其中 `step_link2_anodized_silver.stl` 已由 Seeed 修正侧板方向。校验时使用清单中发布文件的 `sha256`。

在本目录执行以下命令，可用 [SHA256SUMS](SHA256SUMS) 核对许可证、URDF 和全部网格。

```bash
sha256sum -c SHA256SUMS
```
