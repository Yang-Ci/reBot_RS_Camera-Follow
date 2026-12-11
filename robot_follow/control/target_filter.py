#!/usr/bin/env python3
"""
卡尔曼目标滤波器（恒速 CV 模型）——手掌 3D 位置 + 速度联合估计
=================================================================
替代 palm_follow_grasp.py 原来的「帧间差分 + EMA」目标速度估计：

  差分方案的问题：
    tv = (target - prev_target) / CTRL_RATE
    - 分子是带噪声的位置差，分母是 0.01s，噪声被放大 100 倍，
      必须靠 EMA 压 → 引入群延迟（匀速跟随时前馈永远慢半拍）
    - 相机 60fps / 控制 100Hz 不同步：同一帧图像被差分 1~2 次，
      速度估计带量化台阶
  卡尔曼方案：
    状态 x = [px, py, pz, vx, vy, vz]，恒速模型预测 + 观测修正。
    新相机帧到达才 update（观测修正），其余控制周期只 predict
    （纯外推）——天然适配 60fps 检测 / 100Hz 控制的异步结构。
    速度是滤波器内部状态，不经差分，无放大噪声，几乎无群延迟。

第一版只取「速度估计」喂给现有前馈（lead=0，不做延迟外推），
位置通道暂不使用（死区/增益仍用原 target_cam，行为不变）。
后续第二版在此之上加 lead 外推即可，不用改结构。

调参直觉：
  q 大 → 更信观测，跟踪快、噪声多（≈ EMA alpha 调大）
  q 小 → 更信模型，平滑好、响应慢
  r 大 → 同上反方向。先动 q，r 用深度噪声实测值（σ≈2cm → 4e-4）。
"""

import numpy as np


class KalmanTarget3D:
    """恒速模型卡尔曼滤波：掌心 3D 位置/速度估计（异步 predict/update）。"""

    def __init__(self, q=20.0, r=4e-4, r_xy=None, r_z=None):
        self.q = float(q)   # 过程噪声：手的加速度能力 (m/s^2)^2（白噪声加速度谱密度）
        self.r = float(r)   # 标量回退参数，保留旧调用兼容性
        xy = self.r if r_xy is None else float(r_xy)
        zz = self.r if r_z is None else float(r_z)
        self.r_vector = np.array([xy, xy, zz], dtype=np.float64)
        if not np.all(np.isfinite(self.r_vector)) or np.any(self.r_vector <= 0.0):
            raise ValueError("KF 观测噪声方差必须为有限正数")
        self.x = np.zeros(6)              # [px,py,pz, vx,vy,vz]
        self.P = np.eye(6)
        self.P[3:, 3:] *= 10.0            # 速度初值不确定性给大些，收敛更快
        self.H = np.zeros((3, 6))
        self.H[:3, :3] = np.eye(3)        # 只观测位置
        self.q_scale = 1.0                # 自适应过程噪声倍率（外部按创新调整）
        self.initialized = False

    def reset(self):
        """跟随停止/丢手超阈值/自动回 HOME 后调用：丢弃全部状态。"""
        self.x[:] = 0.0
        self.P = np.eye(6)
        self.P[3:, 3:] *= 10.0
        self.q_scale = 1.0
        self.initialized = False

    def _FQ(self, dt):
        """恒速模型状态转移 F 与白噪声加速度过程噪声 Q。"""
        F = np.eye(6)
        F[0, 3] = F[1, 4] = F[2, 5] = dt
        dt2 = dt * dt
        dt3 = dt2 * dt
        Q = np.zeros((6, 6))
        scale = np.asarray(self.q_scale, dtype=np.float64)
        if scale.ndim == 0:
            scale = np.full(3, float(scale))
        if scale.shape != (3,) or not np.all(np.isfinite(scale)):
            raise ValueError("KF 自适应 Q 倍率必须为有限标量或三维向量")
        q = self.q * scale              # 标量旧逻辑与 XYZ 分轴新逻辑共用
        for i in range(3):
            Q[i, i] = dt3 / 3.0 * q[i]
            Q[i, i + 3] = Q[i + 3, i] = dt2 / 2.0 * q[i]
            Q[i + 3, i + 3] = dt * q[i]
        return F, Q

    def predict(self, dt):
        """每个控制周期都调用（无论有没有新观测）。"""
        if not self.initialized:
            return
        F, Q = self._FQ(dt)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, meas, dt):
        """新相机帧到达时调用。meas = 掌心 3D（相机系，米）。"""
        meas = np.asarray(meas, dtype=np.float64)
        if not self.initialized:
            self.x[:3] = meas
            self.initialized = True
            return
        self.predict(dt)
        S = self.H @ self.P @ self.H.T + np.diag(self.r_vector)
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x += K @ (meas - self.H @ self.x)
        self.P = (np.eye(6) - K @ self.H) @ self.P

    def position(self):
        return self.x[:3].copy()

    def velocity(self):
        return self.x[3:].copy()


class BearingDepthEKF(KalmanTarget3D):
    """Use normalized image coordinates and axial depth to correct the 3D CV state."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.lateral_innovation = np.zeros(2)
        self.lateral_quiet = True

    def reset(self):
        super().reset()
        self.lateral_innovation.fill(0.)
        self.lateral_quiet = True

    def update(self, meas, dt):
        point = np.asarray(meas, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all() or point[2] <= 0.:
            return
        if not self.initialized:
            super().update(point, 0.)
            return
        # Damp lateral velocity at rest. A sustained lateral innovation switches
        # back to the constant-velocity model so a moving hand can accelerate.
        z_safe = max(.05, self.x[2])
        ray = self.x[:2] / z_safe
        lateral_error = point[:2] - ray * point[2]
        self.lateral_innovation += -np.expm1(-dt / .05) * (lateral_error - self.lateral_innovation)
        self.lateral_quiet = (np.linalg.norm(self.lateral_innovation) < max(.0024, .0065 * point[2])
                              and np.linalg.norm(self.x[3:5] - ray * self.x[5]) < .055)
        if self.lateral_quiet and dt > 0:
            transition, noise = self._FQ(dt)
            tau = .030
            decay = np.exp(-dt / tau)
            # Integrate white acceleration through the damped velocity model.
            travel = tau * (-np.expm1(-dt / tau))
            velocity_noise = -.5 * tau * np.expm1(-2. * dt / tau)
            for axis in (0, 1):
                transition[axis, axis + 3] = travel
                vel = axis + 3
                transition[vel, vel] = decay
                # Radial motion along a fixed ray still has nonzero X/Y velocity.
                transition[axis, 5] = ray[axis] * (dt - travel)
                transition[vel, 5] = ray[axis] * (1. - decay)
                q = noise[vel, vel] / dt
                noise[axis, axis] = q * tau**2 * (dt - 2. * travel + velocity_noise)
                noise[axis, vel] = noise[vel, axis] = .5 * q * travel**2
                noise[vel, vel] = q * velocity_noise
            self.x = transition @ self.x
            self.P = transition @ self.P @ transition.T + noise
        else:
            self.predict(dt)
        x, y, z = self.x[:3]
        if z <= .05:
            # The projection is singular at the optical center. Reacquire in 3D.
            self.reset()
            super().update(point, 0.)
            return
        ray = np.array([x, y]) / z
        h = np.zeros((3, 6))
        h[:2, :2] = np.eye(2) / z
        h[:2, 2] = -ray / z
        h[2, 2] = 1.
        innovation = np.r_[point[:2] / point[2] - ray, point[2] - z]
        # Keep the previous lateral noise at and below 30 cm.
        # Bound the change in equivalent metric noise at near/far ranges.
        noise_depth = z / np.clip(z / .30, 1., 1.30)
        noise = np.diag(self.r_vector / np.array([noise_depth**2, noise_depth**2, 1.]))
        ph = self.P @ h.T
        gain = np.linalg.solve(h @ ph + noise, ph.T).T
        self.x += gain @ innovation
        residual = np.eye(6) - gain @ h
        self.P = residual @ self.P @ residual.T + gain @ noise @ gain.T
