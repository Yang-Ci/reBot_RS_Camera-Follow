# RS 柔性夹爪模型

网页默认显示标准夹爪，可在“模型预览”中切换到 [Yang-Ci/reBot-DevArm 的柔性夹爪套装](https://github.com/Yang-Ci/reBot-DevArm/tree/f33fa5feb56ef16ee292ff6db28d9aff9e1d8d0c/hardware/reBot_B601_DM/3D_Printed_Parts/Soft_Gripper)。上游说明该套装由 RS、DM 共用。原始 STEP 保存在 `source/`，来源、校验值及变换记录在 `source.json`，许可证见 `LICENSE.txt`（CERN-OHL-W-2.0）。2026-12-02 转换为米制 STL 并适配项目现有的左右滑块坐标，零件形状未修改。

网页的[夹爪装配脚本](../../web/gripper-visual.js)把左右安装座和柔性夹指分别挂到 [STEP 机械臂](../../assets/robot/description/rs-step/README.md)的 `gripper_left`、`gripper_right` 上。两种外观共用原有的滑块、齿条、紧固件和小齿轮。切换夹爪只替换指端组件，保留关节姿态和开度。旧版 `ReBot_Arm_RS_visual.urdf` 仍保留供参考。

安装座后面四孔与金属件的 15 × 10 mm 孔阵列对齐，夹指的三孔与安装座的 20 × 14 mm 孔阵列对齐。右侧沿夹指局部 Z 轴旋转 180° 的变换已包含在导出的网格中。STL 使用米制，不需要额外旋转或缩放。

网页为每个安装座两侧的三孔各绘制一组内六角螺丝，并为滑块接口的四个孔绘制沉头螺丝。螺丝随安装座移动，切换回标准夹爪时一并移除。孔位取自网格，螺丝外形仅作装配示意，选型和尺寸以实物为准。

原始 STL 在局部零位下的名义指尖间隙约为 3.72 mm，带纹路的夹持面还比指尖低 2.3 mm。网页在单侧滑块最后 7.5 mm 行程内逐渐调整柔性接触面的显示形状，使两侧在 0% 时贴合于夹爪中心面。开度达到 15% 时恢复原始形状。安装座、紧固件、关节行程和原始网格文件保持不变。

这只是闭合效果的示意，不模拟材料受力。开合百分比不能换算成实测指尖间距。装配和相机支架间隙尚未实机验证。控制用 URDF 中的质量、惯量和负载仍为原有实测或估算值，不能用本次外观替换推断新夹爪的重力参数。

实物换装后需重新测量 J7 开合角度（`tools/gripper_j7_calibrate.py`，结果写入 `config/grasp.yaml`），并核对新夹指包络与相机支架、桌面的间隙。本次未改动真机角度、速度或控制参数。

从源文件重新生成网格：

```bash
uv run --no-project --with cadquery==2.5.2 python models/soft_gripper/source/build_meshes.py
```

转换时校验七组安装孔位置，导出左右安装座和夹指四份网格到 `assets/robot/description/meshes_rs/`。CAD 依赖只用于离线生成，网页运行无需安装。
