# 腕部相机显示部件

这些文件只用于网页绘制 D435i 和 Gemini 2 的机身及前窗。装配使用本项目的 [D435i 平视安装](../../../../models/wrist_camera/d435i_level.urdf) 和 [Gemini 2 平视安装](../../../../models/wrist_camera/gemini2_level.urdf)。启用详细外观不会更改支架、镜头光学坐标、控制模型或相机标定。

## 版本和加工方式

来源为 Seeed-Projects/reBot-DevArm 的 [RS 腕部相机包](https://github.com/Seeed-Projects/reBot-DevArm/tree/fac6d7361322af4407b4b1953692d42c4ba87d6d/Rebot_Arm_description/RS/cameras)。[source.json](source.json) 记录来源提交和各文件的 SHA-256。

- D435i 使用实际外壳形状替换网页上的矩形占位。上游将 RealSense 的 D435 外壳转换为 19 份米制 STL。本目录将 `cameras/meshes/d435i/wrist_d435i_body_00.stl` 至 `_18.stl` 的三角面数据按编号连接，合并为一个二进制 STL，减少请求和绘制次数。只重写文件头和面数，保留全部 231,186 个三角面、顶点坐标与法向量。
- Gemini 2 复用仓库已有的 [base_link.STL](../../../wrist-cameras/meshes/gemini2/base_link.STL)，与该版本上游机身逐字节相同。网页采用官方模型的石墨色。
- 两款相机的前窗、镜片、镜筒、光圈、装饰环和投射器来自 `cameras/meshes/details/`，单位为毫米。三张贴图来自 `cameras/textures/`。文件均按原样引入。[网页渲染代码](../../../../web/wrist-camera-visual.js) 依据上游 `camera_link` 上各 visual 的局部变换放置机身和前窗，按 [上游投影规则](https://github.com/Seeed-Projects/reBot-DevArm/blob/fac6d7361322af4407b4b1953692d42c4ba87d6d/Rebot_Arm_description/RS/tools/build_wrist_cameras.py) 从几何坐标计算贴图坐标。

## 来源和许可

RealSense 机身源自 [realsenseai/realsense-ros](https://github.com/realsenseai/realsense-ros/tree/9215f26e8348ad5922a608b77882a9bfe05940f0)，Gemini 2 机身源自 [orbbec/OrbbecSDK_ROS2](https://github.com/orbbec/OrbbecSDK_ROS2/tree/c153462518ad674650bafa4464fda72c27ab797a)。两者均采用 [Apache-2.0](Apache-2.0.txt)。光学细节和贴图来自上述 Seeed 项目，来源与授权范围见 [上游第三方模型说明](https://github.com/Seeed-Projects/reBot-DevArm/blob/fac6d7361322af4407b4b1953692d42c4ba87d6d/Rebot_Arm_description/RS/THIRD_PARTY_MODELS.md)。与上游硬件设计相关的许可文本见 [CERN-OHL-W-2.0](CERN-OHL-W-2.0.txt)。本目录未引入上游的倾斜支架。
