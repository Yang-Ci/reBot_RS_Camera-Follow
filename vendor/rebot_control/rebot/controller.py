#!/usr/bin/env python3
"""
Interface layer: reBot B601-RS MIT controller.

Features:
1. Continuously sends position commands in MIT mode
2. Independent speed limit for each joint
3. Real-time monitoring of RobStride MOS temperature
4. Three-level protection: temperature alarm, over-temperature return-to-zero, and emergency disable
5. Slowly returns to zero when Esc or Ctrl+C is pressed or arm.stop() is called
6. Pressing Ctrl+C again during return-to-zero immediately aborts the return and disables the motors

接口层：reBot B601-RS MIT 控制器。

功能：
1. MIT 模式持续发送位置指令
2. 各关节独立的速度限制
3. 实时监控 RobStride MOS 温度
4. 温度报警、超温回零、紧急失能三级保护
5. 按 Esc、Ctrl+C 或调用 arm.stop() 时缓慢回到零点
6. 回零过程中再次按 Ctrl+C，立即中止回零并失能

All hardware and safety parameters come from the configuration layer (rebot/config.py reads config/*.yaml).
所有硬件与安全参数来自配置层（rebot/config.py 读取 config/*.yaml）。

Angle units:
    External target angles: degrees
    MotorBridge MIT commands: radians
角度单位：
    外部目标角度：度
    MotorBridge MIT 指令：弧度
"""

from __future__ import annotations

import math
import signal
import threading
import time
from collections import deque
from contextlib import contextmanager
from itertools import chain
from typing import Iterator, Sequence

from motorbridge import Controller, Mode

try:
    from pynput import keyboard
except Exception:
    keyboard = None

from .return_motion import ReturnPlan, minimum_jerk
from .zero_settle import ZeroSettle, check_drive
from .config import (
    DEFAULT_CONFIG_PATH,
    ControllerConfig,
    load_config,
)


class ReBotRSMITController:
    """reBot B601-RS MIT controller. / reBot B601-RS MIT 控制器。"""

    # Max wait for io_lock during shutdown; avoids deadlock if CAN I/O is stuck.
    # 关机时等待 io_lock 的最长时间；CAN I/O 卡住时避免死锁。
    _IO_LOCK_SHUTDOWN_TIMEOUT_S = 2.0

    # Clear alarm latch when temperature drops this many °C below alarm_c.
    # 温度低于 alarm_c 这么多 °C 时清除报警锁存。
    _TEMP_ALARM_HYSTERESIS_C = 2.0

    def __init__(
        self,
        config: ControllerConfig | None = None,
    ) -> None:
        if config is None:
            config = load_config()

            print(
                "[Config / 配置] Loaded config file: "
                f"{DEFAULT_CONFIG_PATH}"
                " / 已加载配置文件："
                f"{DEFAULT_CONFIG_PATH}"
            )

        self.config = config

        self.channel = self.config.channel
        self.control_hz = float(self.config.control_hz)
        self.telemetry_hz = float(
            self.config.telemetry_hz
        )

        self.temp_alarm_c = float(
            self.config.temperatures.alarm_c
        )
        self.temp_return_zero_c = float(
            self.config.temperatures.return_zero_c
        )
        self.temp_disconnect_c = float(
            self.config.temperatures.disconnect_c
        )

        self.motor_count = len(self.config.motors)

        self.controller: Controller | None = None
        self.motors = []

        # Final target set by the user, unit: radians. / 用户设置的最终目标，单位：弧度。
        self.target_positions = [
            0.0 for _ in self.config.motors
        ]

        # The target actually sent to the motors after speed limiting, unit: radians.
        # 经过速度限制后实际发送给电机的目标，单位：弧度。
        self.command_positions = [
            0.0 for _ in self.config.motors
        ]

        self.max_speeds_rad_s = [
            math.radians(20.0)
            for _ in self.config.motors
        ]

        self._home_waypoints: Iterator[list[float]] | None = None
        self.target_lock = threading.RLock()
        self.io_lock = threading.RLock()
        self.shutdown_lock = threading.Lock()

        self.worker_stop_event = threading.Event()
        self.abort_return_event = threading.Event()
        self.shutdown_done_event = threading.Event()

        self.control_thread: threading.Thread | None = None
        self.telemetry_thread: threading.Thread | None = None
        self.shutdown_thread: threading.Thread | None = None

        self.keyboard_listener = None

        self.started = False
        self.shutdown_started = False

        self.return_to_zero_requested = True
        self.thermal_return_requested = False
        self.thermal_return_factory = None
        self.prepared_return_factory = None
        self.zero_verified = False
        self.disable_succeeded = False
        self.emergency_disconnect_requested = False

        self._return_trace = deque(maxlen=1024)
        self.shutdown_reason = ""
        self.signal_count = 0
        self.last_error: Exception | None = None

        self.last_temperatures: list[float | None] = [
            None for _ in self.config.motors
        ]

        # Edge-triggered temperature alarm state per motor. / 每个电机的温度报警边沿状态。
        self._temp_alarm_active = [
            False for _ in self.config.motors
        ]

    # -------------------------------------------------------------------------
    # IO lock helpers / IO 锁辅助
    # -------------------------------------------------------------------------

    def _try_acquire_io_lock(
        self,
        timeout: float | None = None,
    ) -> bool:
        """Acquire io_lock; timeout=None blocks. / 获取 io_lock；timeout=None 时阻塞等待。"""

        if timeout is None:
            self.io_lock.acquire()
            return True

        return self.io_lock.acquire(timeout=timeout)

    @contextmanager
    def _io_lock_guard(
        self,
        timeout: float | None = None,
    ) -> Iterator[None]:
        """Context manager for io_lock with optional timeout. / 带可选超时的 io_lock 上下文管理器。"""

        acquired = self._try_acquire_io_lock(timeout)

        if not acquired:
            raise TimeoutError(
                f"Timed out waiting for io_lock after {timeout}s"
                f" / 等待 io_lock 超时（{timeout} 秒）"
            )

        try:
            yield
        finally:
            self.io_lock.release()

    # -------------------------------------------------------------------------
    # Connection and startup / 连接与启动
    # -------------------------------------------------------------------------

    def connect(self) -> None:
        """Connect CAN, register motors, switch to MIT mode, and enable.
        连接 CAN、注册电机、切换 MIT 模式并使能。"""

        if self.controller is not None:
            return

        print(f"[Connect / 连接] Opening CAN interface: {self.channel} / 打开 CAN 接口：{self.channel}")

        self.controller = Controller(self.channel)

        try:
            for motor_config in self.config.motors:
                motor = self.controller.add_robstride_motor(
                    motor_config.motor_id,
                    self.config.host_id,
                    motor_config.model,
                )

                self.motors.append(motor)

                print(
                    f"[Connect / 连接] Motor {motor_config.motor_id} "
                    f"({motor_config.model}) registered / "
                    f"电机 {motor_config.motor_id} "
                    f"({motor_config.model}) 已注册"
                )

            for index, motor in enumerate(self.motors):
                motor_id = self.config.motors[index].motor_id

                print(
                    f"[Connect / 连接] Motor {motor_id} "
                    "switching to MIT mode / "
                    f"电机 {motor_id} "
                    "切换到 MIT 模式"
                )

                with self._io_lock_guard():
                    motor.ensure_mode(
                        Mode.MIT,
                        1000,
                    )

                time.sleep(0.05)

            # mechPos (0x7019) is reliably readable after enable.
            # 使能后 mechPos (0x7019) 才可稳定读取。
            with self._io_lock_guard():
                self.controller.enable_all()

            time.sleep(0.30)

            print("[Connect / 连接] All motors enabled / 所有电机已使能")

            # Read actual positions after enable to seed targets and avoid a jump.
            # 使能后读取实际位置，作为目标初值，避免突然跳动。
            current_positions = self._read_positions_rad()

            with self.target_lock:
                self.target_positions[:] = current_positions
                self.command_positions[:] = current_positions
                self._home_waypoints = None

            print(
                "[Connect / 连接] Current angles: "
                f"{[round(math.degrees(x), 2) for x in current_positions]}"
                " / 当前角度："
                f"{[round(math.degrees(x), 2) for x in current_positions]}"
            )

        except Exception:
            self._disable_and_close()
            raise

    def start(
        self,
        *,
        enable_esc: bool = True,
        install_signal_handlers: bool = True,
    ) -> None:
        """Start the MIT control thread and the temperature monitoring thread.
        启动 MIT 控制线程和温度监控线程。"""

        if self.started:
            return

        self.zero_verified = self.disable_succeeded = False
        self.thermal_return_requested = self.emergency_disconnect_requested = False
        self.connect()

        self.worker_stop_event.clear()
        self.abort_return_event.clear()
        self.shutdown_done_event.clear()

        self.shutdown_started = False
        self.signal_count = 0
        self.last_error = None
        self._temp_alarm_active = [
            False for _ in self.config.motors
        ]
        self.started = True

        self.control_thread = threading.Thread(
            target=self._control_loop,
            name="rebot-rs-mit-control",
            daemon=True,
        )
        self.control_thread.start()

        self.telemetry_thread = threading.Thread(
            target=self._temperature_loop,
            name="rebot-rs-temperature",
            daemon=True,
        )
        self.telemetry_thread.start()

        if enable_esc:
            self._start_keyboard_listener()

        if (
            install_signal_handlers
            and threading.current_thread()
            is threading.main_thread()
        ):
            signal.signal(
                signal.SIGINT,
                self._signal_handler,
            )
            signal.signal(
                signal.SIGTERM,
                self._signal_handler,
            )

        print(
            f"[Start / 启动] MIT rate: "
            f"{self.control_hz:.0f} Hz"
            f" / MIT 频率："
            f"{self.control_hz:.0f} Hz"
        )
        print(
            f"[Start / 启动] Temperature refresh: "
            f"{self.telemetry_hz:.1f} Hz"
            f" / 温度刷新："
            f"{self.telemetry_hz:.1f} Hz"
        )
        print(
            "[Start / 启动] Temperature thresholds: "
            f"alarm={self.temp_alarm_c:.1f}°C, "
            f"return-to-zero={self.temp_return_zero_c:.1f}°C, "
            f"disconnect={self.temp_disconnect_c:.1f}°C"
            " / 温度阈值："
            f"报警={self.temp_alarm_c:.1f}°C，"
            f"回零={self.temp_return_zero_c:.1f}°C，"
            f"断开={self.temp_disconnect_c:.1f}°C"
        )
        print(
            "[Start / 启动] Esc / Ctrl+C / arm.stop() "
            "will slowly return to zero and then disable / "
            "Esc / Ctrl+C / arm.stop() "
            "会缓慢回零后失能"
        )

    # -------------------------------------------------------------------------
    # MIT control / MIT 控制
    # -------------------------------------------------------------------------

    def _control_loop(self) -> None:
        """Continuously generate speed-limited targets and send MIT commands.
        持续生成带速度限制的目标并发送 MIT 指令。"""

        period = 1.0 / self.control_hz
        next_tick = time.perf_counter()

        while not self.worker_stop_event.is_set():
            try:
                with self.target_lock:
                    targets = self.target_positions
                    if self._home_waypoints is not None:
                        waypoint = next(self._home_waypoints, None)
                        if waypoint is None:
                            self._home_waypoints = None
                        else:
                            targets = waypoint + targets[6:]
                    for index in range(self.motor_count):
                        target = targets[index]
                        command = self.command_positions[index]

                        error = target - command

                        max_step = (
                            self.max_speeds_rad_s[index]
                            * period
                        )

                        step = max(
                            -max_step,
                            min(max_step, error),
                        )

                        self.command_positions[index] += step

                    commands = self.command_positions.copy()

                self._send_mit_positions(commands)

            except Exception as error:
                self.last_error = error

                print(
                    f"\n[Control error / 控制错误] {error}"
                )

                # Do not attempt return-to-zero on a communication failure.
                # 通信异常时不再尝试回零。
                self.request_stop(
                    reason=(
                        f"Control communication error: {error}"
                        f" / 控制通信异常：{error}"
                    ),
                    return_to_zero=False,
                    emergency=True,
                    wait=False,
                )
                return

            next_tick += period
            sleep_time = next_tick - time.perf_counter()

            if sleep_time > 0:
                time.sleep(sleep_time)
            else:
                next_tick = time.perf_counter()

    def _send_mit_positions(
        self,
        positions_rad: Sequence[float],
        *,
        lock_timeout: float | None = None,
    ) -> None:
        """Send a set of MIT position commands to all motors.
        向全部电机发送一组 MIT 位置指令。"""

        with self._io_lock_guard(lock_timeout):
            for index, motor in enumerate(self.motors):
                motor_config = self.config.motors[index]

                motor.send_mit(
                    float(positions_rad[index]),
                    0.0,
                    float(motor_config.kp),
                    float(motor_config.kd),
                    0.0,
                )

    # -------------------------------------------------------------------------
    # External control interface / 外部控制接口
    # -------------------------------------------------------------------------

    def set_joint_angles(
        self,
        angles_deg: Sequence[float],
    ) -> None:
        """
        Set the target angles of all joints.

        Example:
            arm.set_joint_angles(
                [50, 0, 0, 0, 0, 0, 0]
            )

        设置全部关节与夹爪目标角度。

        示例：
            arm.set_joint_angles(
                [50, 0, 0, 0, 0, 0, 0]
            )
        """

        if self.shutdown_started:
            return

        if len(angles_deg) != self.motor_count:
            raise ValueError(
                f"Must provide {self.motor_count} angles, "
                f"received {len(angles_deg)}"
                f" / 必须提供 {self.motor_count} 个角度，"
                f"当前收到 {len(angles_deg)} 个"
            )

        positions = []

        for index, angle in enumerate(angles_deg):
            value = float(angle)

            if not math.isfinite(value):
                raise ValueError(
                    f"Invalid angle for joint {index + 1}"
                    f" / 关节 {index + 1} 的角度无效"
                )

            positions.append(math.radians(value))

        with self.target_lock:
            self._home_waypoints = None
            self.target_positions[:] = positions

    def set_home_target(self, angles_deg: Sequence[float]) -> float:
        """Schedule a synchronized J1–J6 move on the MIT sender and return its duration."""
        with self.target_lock:
            if self.shutdown_started:
                raise RuntimeError('控制器正在停机，中止 HOME 规划')
            self.set_joint_angles(angles_deg)
            start = self.command_positions[:6]
            goal = self.target_positions[:6]
            travel = max(abs(b - a) / speed for a, b, speed in
                         zip(start, goal, self.max_speeds_rad_s))
            # DigitalTwin safe_home uses twice the longest axis travel time.
            steps = max(1, math.ceil(2.0 * travel * self.control_hz))
            self._home_waypoints = self._home_samples(start, goal, steps)
            return steps / self.control_hz

    def _home_samples(self, start, goal, steps):
        for tick in range(1, steps):
            progress = minimum_jerk(tick / steps)
            yield [a + (b - a) * progress for a, b in zip(start, goal)]
        yield goal

    def set_joint_angle(
        self,
        joint_id: int,
        angle_deg: float,
    ) -> None:
        """Modify the target angle of a single joint only. / 只修改一个关节的目标角度。"""

        if self.shutdown_started:
            return

        if not 1 <= joint_id <= self.motor_count:
            raise ValueError(
                f"joint_id must be 1-{self.motor_count}"
                f" / joint_id 必须为 1-{self.motor_count}"
            )

        value = float(angle_deg)

        if not math.isfinite(value):
            raise ValueError("Invalid angle_deg / angle_deg 无效")

        with self.target_lock:
            if joint_id <= 6:
                self._home_waypoints = None
            self.target_positions[joint_id - 1] = (
                math.radians(value)
            )

    def set_max_speeds(
        self,
        speeds_deg_s: Sequence[float],
    ) -> None:
        """Set the maximum motion speed of each joint, unit: degrees/second.
        设置各关节的最大运动速度，单位：度/秒。"""

        if len(speeds_deg_s) != self.motor_count:
            raise ValueError(
                f"Must provide {self.motor_count} speeds"
                f" / 必须提供 {self.motor_count} 个速度"
            )

        speeds_rad_s = []

        for index, speed in enumerate(speeds_deg_s):
            value = float(speed)

            if not math.isfinite(value) or value <= 0:
                raise ValueError(
                    f"Speed of joint {index + 1} must be greater than 0"
                    f" / 关节 {index + 1} 的速度必须大于 0"
                )

            speeds_rad_s.append(
                math.radians(value)
            )

        with self.target_lock:
            self.max_speeds_rad_s[:] = speeds_rad_s

    def get_target_angles(self) -> list[float]:
        """Return the final target angles, unit: degrees. / 返回最终目标角度，单位：度。"""

        with self.target_lock:
            values = self.target_positions.copy()

        return [
            math.degrees(value)
            for value in values
        ]

    def get_command_angles(self) -> list[float]:
        """Return the smoothed target angles currently being sent, unit: degrees.
        返回当前实际发送的平滑目标角度，单位：度。"""

        with self.target_lock:
            values = self.command_positions.copy()

        return [
            math.degrees(value)
            for value in values
        ]

    def read_joint_angles(self) -> list[float]:
        """Read the actual mechanical positions once, unit: degrees.
        读取一次实际机械位置，单位：度。"""

        return [
            math.degrees(value)
            for value in self._read_positions_rad()
        ]

    def disable_motors(self) -> None:
        """Disable all motors without closing CAN.
        失能所有电机，但不关闭 CAN 连接。"""

        if self.controller is None:
            return

        with self._io_lock_guard():
            self.controller.disable_all()

        print(
            "[Disable / 失能] All motors disabled / "
            "所有电机已失能"
        )

    # -------------------------------------------------------------------------
    # Position and temperature reading / 位置与温度读取
    # -------------------------------------------------------------------------

    def _read_positions_rad(self) -> list[float]:
        """Read the RobStride mechPos parameter 0x7019. / 读取 RobStride mechPos 参数 0x7019。"""

        positions = []

        with self._io_lock_guard():
            for index, motor in enumerate(self.motors):
                try:
                    position = motor.robstride_get_param_f32(
                        0x7019,
                        timeout_ms=500,
                    )

                    position = float(position)
                    if not math.isfinite(position):
                        raise ValueError('电机位置无效')
                    positions.append(position)

                except Exception as error:
                    motor_id = (
                        self.config.motors[index].motor_id
                    )

                    raise RuntimeError(
                        f"Failed to read position of motor {motor_id}: "
                        f"{error}"
                        f" / 电机 {motor_id} 位置读取失败："
                        f"{error}"
                    ) from error

        return positions

    @staticmethod
    def _safe_float(value) -> float | None:
        try:
            number = float(value)
        except (TypeError, ValueError):
            return None

        if not math.isfinite(number):
            return None

        return number

    def _read_temperatures_once(
        self,
    ) -> list[float | None]:
        """Request new feedback and read the MOS temperature of each motor.
        请求新反馈并读取每个电机的 MOS 温度。"""

        temperatures: list[float | None] = []

        with self._io_lock_guard():
            for motor in self.motors:
                state = None

                try:
                    motor.request_feedback()
                except Exception:
                    pass

                try:
                    if self.controller is not None:
                        self.controller.poll_feedback_once()
                except Exception:
                    pass

                try:
                    state = motor.get_state()
                except Exception:
                    state = None

                if state is None:
                    temperatures.append(None)
                    continue

                temperatures.append(
                    self._safe_float(
                        getattr(state, "t_mos", None)
                    )
                )

        self.last_temperatures = temperatures
        return temperatures

    @staticmethod
    def _thermal_event(action: str, motor_id: int, temperature: float) -> None:
        """Machine-readable edge for the dashboard. No extra CAN transactions."""
        try:
            print(f"\n[thermal] {action} J{motor_id} {temperature:.1f}", flush=True)
        except OSError:
            pass

    def _report_temperature_alerts(
        self,
        temperatures: list[float | None],
    ) -> None:
        """Log temperature alarms once per over-threshold episode per motor.
        每个电机每次超温只报警一次。"""

        hysteresis = self._TEMP_ALARM_HYSTERESIS_C

        for index, temp in enumerate(temperatures):
            if temp is None:
                continue

            motor_id = self.config.motors[index].motor_id

            if temp >= self.temp_alarm_c:
                if not self._temp_alarm_active[index]:
                    self._temp_alarm_active[index] = True
                    self._thermal_event("warning", motor_id, temp)

                    print(
                        "\n[Temp alarm / 温度报警] "
                        f"Motor {motor_id} MOS="
                        f"{temp:.1f}°C, "
                        "arm keeps running / "
                        f"电机 {motor_id} MOS="
                        f"{temp:.1f}°C，"
                        "机械臂继续运行"
                    )

            elif self._temp_alarm_active[index] and temp < self.temp_alarm_c - hysteresis:
                self._temp_alarm_active[index] = False
                self._thermal_event("clear", motor_id, temp)

    def _temperature_loop(self) -> None:
        """Execute the three-level temperature protection. / 执行三级温度保护。"""

        period = 1.0 / self.telemetry_hz

        while not self.worker_stop_event.wait(period):
            try:
                temperatures = self._read_temperatures_once()

            except Exception as error:
                print(
                    f"\n[Temp / 温度] Feedback read failed: {error}"
                    f" / 反馈读取失败：{error}"
                )
                continue

            valid_temperatures = [
                (index, temp)
                for index, temp in enumerate(temperatures)
                if temp is not None
            ]

            if not valid_temperatures:
                continue

            hottest_index, hottest_temp = max(
                valid_temperatures,
                key=lambda item: item[1],
            )

            hottest_motor_id = self.config.motors[
                hottest_index
            ].motor_id

            if hottest_temp >= self.temp_disconnect_c:
                print(
                    "\n[Emergency disconnect / 紧急断开] "
                    f"Motor {hottest_motor_id} MOS="
                    f"{hottest_temp:.1f}°C, "
                    "disabling immediately, no return-to-zero / "
                    f"电机 {hottest_motor_id} MOS="
                    f"{hottest_temp:.1f}°C，"
                    "立即失能，不再回零"
                )

                self.request_stop(
                    reason=(
                        f"Motor {hottest_motor_id} "
                        "reached the emergency disconnect temperature"
                        f" / 电机 {hottest_motor_id} "
                        "达到紧急断开温度"
                    ),
                    return_to_zero=False,
                    emergency=True,
                    wait=False,
                )
                self._thermal_event("disconnect", hottest_motor_id, hottest_temp)
                return

            if hottest_temp >= self.temp_return_zero_c:
                print(
                    "\n[High-temp return / 高温回零] "
                    f"Motor {hottest_motor_id} MOS="
                    f"{hottest_temp:.1f}°C, "
                    "stopping motion and slowly returning to zero / "
                    f"电机 {hottest_motor_id} MOS="
                    f"{hottest_temp:.1f}°C，"
                    "停止运动并缓慢回零"
                )

                self.request_stop(
                    reason=(
                        f"Motor {hottest_motor_id} "
                        "reached the return-to-zero temperature"
                        f" / 电机 {hottest_motor_id} "
                        "达到回零温度"
                    ),
                    return_to_zero=True,
                    thermal=True,
                    wait=False,
                )
                self._thermal_event("return", hottest_motor_id, hottest_temp)
                return

            self._report_temperature_alerts(temperatures)

    # -------------------------------------------------------------------------
    # Esc and Ctrl+C / Esc 和 Ctrl+C
    # -------------------------------------------------------------------------

    def _start_keyboard_listener(self) -> None:
        if keyboard is None:
            print(
                "[Keyboard / 键盘] pynput is not installed or unavailable, "
                "Esc disabled; Ctrl+C and stop() still work / "
                "未安装或无法使用 pynput，"
                "Esc 功能关闭；Ctrl+C 和 stop() 仍然有效"
            )
            return

        try:
            self.keyboard_listener = keyboard.Listener(
                on_press=self._on_key_press
            )
            self.keyboard_listener.start()

        except Exception as error:
            self.keyboard_listener = None

            print(
                f"[Keyboard / 键盘] Failed to start Esc listener: {error}"
                f" / Esc 监听启动失败：{error}"
            )

    def _on_key_press(self, key) -> bool | None:
        if keyboard is not None and key == keyboard.Key.esc:
            print(
                "\n[Exit / 退出] Esc detected, "
                "slowly returning to zero / "
                "检测到 Esc，"
                "正在缓慢回到零点"
            )

            self.request_stop(
                reason="User pressed Esc / 用户按下 Esc",
                return_to_zero=True,
                wait=False,
            )
            return False

        return None

    def _signal_handler(self, signum, _frame) -> None:
        self.signal_count += 1

        if self.signal_count == 1:
            print(
                f"\n[Exit / 退出] Received signal {signum}, "
                "slowly returning to zero / "
                f"收到信号 {signum}，"
                "正在缓慢回到零点"
            )

            self.request_stop(
                reason=f"Received signal {signum} / 收到信号 {signum}",
                return_to_zero=True,
                wait=False,
            )

        else:
            print(
                "\n[Exit / 退出] Second Ctrl+C received, "
                "aborting return-to-zero and disabling immediately / "
                "第二次收到 Ctrl+C，"
                "立即中止回零并失能"
            )

            self.abort_return_event.set()
            self.worker_stop_event.set()

    # -------------------------------------------------------------------------
    # Safe stop and return-to-zero / 安全停止与回零
    # -------------------------------------------------------------------------

    def request_stop(
        self,
        *,
        reason: str = "stop() called / 调用 stop()",
        return_to_zero: bool = True,
        thermal: bool = False,
        emergency: bool = False,
        wait: bool = False,
        position_return_factory=None,
    ) -> None:
        """Request a stop. The first call creates the safe shutdown thread.
        请求停止。第一次调用会创建安全停止线程。"""

        with self.shutdown_lock:
            if not self.shutdown_started:
                self.shutdown_started = True
                self.shutdown_reason = reason

                self.return_to_zero_requested = bool(
                    return_to_zero
                )
                self.thermal_return_requested = bool(
                    thermal
                )
                self.emergency_disconnect_requested = bool(
                    emergency
                )

                self.shutdown_thread = threading.Thread(
                    target=self._shutdown_worker,
                    args=(position_return_factory,),
                    name="rebot-rs-safe-shutdown",
                    daemon=True,
                )
                self.shutdown_thread.start()
            elif emergency:
                self.emergency_disconnect_requested = True
                self.abort_return_event.set()
            elif thermal:
                self.thermal_return_requested = True

        if (
            wait
            and self.shutdown_thread is not None
            and threading.current_thread()
            is not self.shutdown_thread
        ):
            self.shutdown_done_event.wait()

    def stop(
        self,
        *,
        return_to_zero: bool = True,
        wait: bool = True,
        position_return_factory=None,
    ) -> None:
        """
        Stop interface called by external programs.

        Default:
            slowly return to zero -> disable -> close CAN

        外部程序调用的停止接口。

        默认：
            缓慢回零 -> 失能 -> 关闭 CAN
        """

        self.request_stop(
            reason="Program called arm.stop() / 程序调用 arm.stop()",
            return_to_zero=return_to_zero,
            wait=wait,
            position_return_factory=position_return_factory,
        )

    def _shutdown_worker(self, position_return_factory=None) -> None:
        print(
            f"\n[Stop / 停止] Reason: {self.shutdown_reason}"
            f" / 原因：{self.shutdown_reason}"
        )

        # First stop the normal MIT control and temperature threads.
        # 先停止正常 MIT 控制和温度线程。
        self.worker_stop_event.set()

        current_thread = threading.current_thread()

        for thread_name, thread in (
            ("control", self.control_thread),
            ("temperature", self.telemetry_thread),
        ):
            if (
                thread is not None
                and thread is not current_thread
                and thread.is_alive()
            ):
                thread.join(timeout=3.0)

                if thread.is_alive():
                    print(
                        f"\n[Stop / 停止] {thread_name} thread did not exit "
                        "within 3 s (CAN I/O may be stuck); "
                        "continuing shutdown / "
                        f"{thread_name} 线程 3 秒内未退出"
                        "（CAN I/O 可能卡住）；"
                        "继续关机"
                    )

        if self.keyboard_listener is not None:
            try:
                self.keyboard_listener.stop()
            except Exception:
                pass

        try:
            if (
                self.return_to_zero_requested
                and not self.emergency_disconnect_requested
                and self.controller is not None
                and self.motors
            ):
                if any(t is not None and t.is_alive()
                       for t in (self.control_thread, self.telemetry_thread)):
                    raise RuntimeError('控制或温度线程未退出，取消回零')
                self.zero_verified = self._safe_return_to_zero(position_return_factory)
            elif self.emergency_disconnect_requested:
                print('[zero] abort 紧急停机，跳过回零', flush=True)

        except Exception as error:
            self.last_error = error
            print(f'[zero] fault 回零未确认，{error}', flush=True)
            print(
                f"\n[Return-to-zero error / 回零错误] {error}"
            )

        finally:
            self._disable_and_close()

            self.started = False
            try:
                if self.normal_return_complete:
                    print('[zero] complete 实测零位已确认，失能指令已成功发送', flush=True)
                for elapsed, phase, cmd, actual in self._return_trace:
                    print(f"[回零诊断] t={elapsed:.3f}s {phase} J2/J3/J4/J5 指令°={cmd} 反馈°={actual}")
                print("[Stop / 停止] Shutdown finished / 停机流程结束")
            finally:
                self._return_trace.clear()
                self.shutdown_done_event.set()

    @property
    def normal_return_complete(self):
        # The SDK acknowledges the disable call, not the physical state of the load.
        return (self.zero_verified and self.disable_succeeded and self.last_error is None
                and not self.thermal_return_requested and not self.emergency_disconnect_requested
                and not self.abort_return_event.is_set())

    def _return_feedback(self, poll):
        """Supervise all drives while both background workers are stopped."""
        samples = [motor.get_state_snapshot() for motor in self.motors]
        temperatures = []
        for motor, cfg, sample in zip(self.motors, self.config.motors, samples, strict=True):
            if sample is None or not 0. <= sample.feedback_age_s <= ZeroSettle.MAX_AGE:
                temperatures.append(None)
                continue
            check_drive(sample.state, cfg.motor_id)
            # MotorBridge's snapshot omits the separate fault register. get_state
            # reads the same local cache without issuing another CAN request.
            state = motor.get_state()
            if state is None:
                raise RuntimeError(f'J{cfg.motor_id} 无法读取故障状态')
            if state.fault_code:
                raise RuntimeError(f'J{cfg.motor_id} 驱动故障 {state.fault_code}')
            temperatures.append(self._safe_float(sample.state.t_mos))

        def hottest(values):
            return max(((v, i) for i, v in enumerate(values) if v is not None),
                       default=(-math.inf, None))

        temp, index = hottest(temperatures)
        if poll and None in temperatures and temp < self.temp_disconnect_c:
            fallback = self._read_temperatures_once()
            # A poll for one missing drive may also reveal a trip on another.
            for i, (cached, polled) in enumerate(zip(temperatures, fallback, strict=True)):
                if polled is not None and (cached is None or polled > cached):
                    temperatures[i] = polled
            temp, index = hottest(temperatures)
        if temp >= self.temp_disconnect_c:
            self.emergency_disconnect_requested = True
            self._thermal_event("disconnect", self.config.motors[index].motor_id, temp)
            raise RuntimeError(f'回零时 J{index+1} MOS={temp:.1f}°C，紧急失能')
        if temp >= self.temp_return_zero_c and not self.thermal_return_requested:
            self.thermal_return_requested = True
            self._thermal_event("return", self.config.motors[index].motor_id, temp)
        if poll:
            self.last_temperatures = temperatures
            self._report_temperature_alerts(temperatures)
            if None in temperatures:
                raise RuntimeError('回零期间无法确认电机温度')
        return samples

    def _wait_return_tick(self, last_dispatch, period):
        if last_dispatch is not None:
            remaining = last_dispatch + period - time.perf_counter()
            # A late tick must not be followed by a burst of commands.
            time.sleep(remaining if remaining > 0. else period)
        if self.abort_return_event.is_set() or self.emergency_disconnect_requested:
            print('[zero] abort 已中止回零', flush=True)
            return False
        return True

    def _safe_return_to_zero(self, position_return_factory=None) -> bool:
        """Park at raw motor zero. HOME and FK offsets never enter this path."""
        start_time = time.monotonic()
        if not self._wait_return_tick(None, 0.):
            return False
        if len(self.motors) != self.motor_count:
            raise RuntimeError('回零电机数量不匹配')
        if position_return_factory is None:
            position_return_factory = (self.thermal_return_factory if self.thermal_return_requested
                                       else self.prepared_return_factory)

        def record(phase, commands, *, direct=None):
            # Diagnostics read SDK memory only. Never add a CAN transaction or
            # wait for stdout while the return trajectory is being sent.
            cmd = None
            try:
                cmd = [round(math.degrees(v), 2) for v in commands[1:5]]
                if direct is None:
                    samples = [motor.get_state_snapshot() for motor in self.motors[1:5]]
                    actual = [round(math.degrees(s.state.pos), 2)
                              if s is not None and 0 <= s.feedback_age_s <= 0.04
                              and math.isfinite(s.state.pos) else None for s in samples]
                else:
                    actual = [round(math.degrees(v), 2) for v in direct[1:5]]
                self._return_trace.append((time.monotonic() - start_time, phase, cmd, actual))
            except Exception:
                self._return_trace.append((time.monotonic() - start_time, phase, cmd, None))


        support = None
        measured = False
        with self.target_lock:
            previous = self.command_positions.copy()
        try:
            start = self._read_positions_rad()
            if len(start) != self.motor_count or not all(map(math.isfinite, start)):
                raise ValueError('实际关节角无效')
        except Exception as error:
            print(f'[回零诊断] 无法读取实际角度，使用当前指令角度和保守限速，{error}')
            start = previous
            record('切换前（指令）', start)
        else:
            measured = True
            record('切换前（直接读数）', previous, direct=start)
            if position_return_factory is not None:
                try:
                    support = position_return_factory(previous, start, start_time)
                except Exception as error:
                    print(f'[回零诊断] 无法交接重力补偿，使用位置回零，{error}')

        cfg = self.config.return_zero
        motor_ids = [motor.motor_id for motor in self.config.motors]
        plan = ReturnPlan.build(start, cfg, self.control_hz, motor_ids=motor_ids,
                                thermal=self.thermal_return_requested, measured=measured,
                                handoff=None if support is None else support.handoff_position)
        period = 1. / self.control_hz
        print(f'[回零规划] 支撑交接 {plan.handoff_steps * period:.2f} 秒，'
              f'运动 {plan.motion_steps * period:.2f} 秒，机械臂 {plan.speed_deg_s:g}°/s，'
              f'夹爪 {plan.gripper_speed_deg_s:g}°/s', flush=True)

        timeout = self._IO_LOCK_SHUTDOWN_TIMEOUT_S
        next_check = next_sample = start_time
        last_dispatch = None
        longest_gap = 0.
        zero = [0.] * self.motor_count
        last_reply = [time.monotonic()] * self.motor_count
        sequence = [None] * self.motor_count
        for commands, weight in chain(plan.samples(), [(zero, 1.)]):
            if not self._wait_return_tick(last_dispatch, period):
                return False
            now = time.monotonic()
            samples = self._return_feedback(now >= next_check)
            if now >= next_check:
                next_check = now + 1. / self.telemetry_hz
            for i, sample in enumerate(samples):
                if sample is not None and 0. <= sample.feedback_age_s <= ZeroSettle.MAX_AGE:
                    if sequence[i] is not None and sample.feedback_sequence < sequence[i]:
                        raise RuntimeError(f'J{motor_ids[i]} 回零反馈序号回退')
                    if sequence[i] != sample.feedback_sequence and math.isfinite(sample.state.pos):
                        sequence[i] = sample.feedback_sequence
                        last_reply[i] = now - sample.feedback_age_s
                if now - last_reply[i] > ZeroSettle.LOSS_TIMEOUT:
                    raise RuntimeError(f'J{motor_ids[i]} 回零反馈超过 100 ms 未更新')
            if self.thermal_return_requested:
                # A thermal trip during a fast J7 return must also slow the
                # remaining samples. Never advance the plan to catch up.
                speed = min(cfg.thermal_max_speed_deg_s, cfg.max_speed_deg_s)
                slowed = max(plan.speed_deg_s, plan.gripper_speed_deg_s) / speed / self.control_hz
                if slowed > period and last_dispatch is not None:
                    time.sleep(slowed - period)
                period = max(period, slowed)
            if not self._wait_return_tick(None, 0.):
                return False
            dispatched = time.perf_counter()
            if last_dispatch is not None:
                longest_gap = max(longest_gap, dispatched - last_dispatch)
            last_dispatch = dispatched
            if support is None:
                sent = self._send_mit_positions(commands, lock_timeout=timeout)
            else:
                sent = support.send_return(commands, weight=weight, lock_timeout=timeout)
            actual_command = commands if sent is None else sent
            with self.target_lock:
                self.command_positions[:] = actual_command
                self.target_positions[:] = actual_command
            if now >= next_sample:
                record('支撑交接' if weight < 1. else '回零途中', actual_command)
                next_sample = now + .02

        record('最后零位指令', zero)
        try:
            return self._verify_zero(motor_ids, support, record, last_dispatch)
        finally:
            print(f'[回零诊断] 运动段最长发包间隔 {longest_gap * 1000:.2f} ms')
            if support is not None and support.return_fallback is not None:
                print(f'[回零诊断] 补偿已渐退为位置控制，{support.return_warning}')

    def _verify_zero(self, motor_ids, support, record, last_dispatch):
        cfg = self.config.return_zero
        zero = [0.] * self.motor_count
        started = time.monotonic()
        arm = ZeroSettle(cfg, started, motor_ids[:6])
        grip = ZeroSettle(cfg, started, motor_ids[6:]) if len(motor_ids) > 6 else None
        period = 1. / self.control_hz
        timeout = self._IO_LOCK_SHUTDOWN_TIMEOUT_S
        send_hold = support.zero_holder() if support is not None else None
        next_record = next_check = started
        next_progress = started + .25
        protecting = False
        grip_error = None
        print(f'[zero] checking 正在确认 {self.motor_count} 个电机的实测零位', flush=True)
        while self._wait_return_tick(last_dispatch, period):
            now = time.monotonic()
            if now <= started:
                raise RuntimeError('回零确认时钟无效')
            samples = self._return_feedback(now >= next_check)
            if now >= next_check:
                next_check = now + 1. / self.telemetry_hz
            if not self._wait_return_tick(None, 0.):
                return False
            timed_out = now - started >= cfg.zero_timeout_s
            arm_ok = arm.observe(samples[:6], now, allow_residual=(
                timed_out and not self.thermal_return_requested))
            grip_ok = grip is None or grip.observe(samples[6:], now)
            if now >= next_record:
                record('零位确认', zero)
                next_record = now + (.25 if protecting else .02)
            if timed_out and self.thermal_return_requested:
                raise RuntimeError('高温回零未及时确认，执行保护失能')
            if timed_out and grip and grip.new_frame and not grip_ok and not grip_error:
                # A blocked gripper must neither keep closing nor release an
                # unsettled arm. Hold J7 at its measured angle until J1–J6 settle.
                grip_error = f'夹爪未稳定到达零位，{grip.reason}'
                zero[6] = math.radians(grip.angles[0])
                with self.target_lock:
                    self.command_positions[6] = self.target_positions[6] = zero[6]
                print(f'[zero] fault {grip_error}，停止夹爪回零，等待机械臂稳定', flush=True)
            if arm_ok and grip_error:
                print(f'[zero] fault {grip_error}，机械臂已稳定，执行保护失能', flush=True)
                return False
            if arm_ok and grip_ok:
                angles = arm.angles + (grip.angles if grip else [])
                details = f'连续稳定 {cfg.settle_time_s:.2f} 秒，实测角度 {[round(v, 3) for v in angles]}°'
                if arm.residual:
                    print(f'[zero] residual {details}，仍有残差，保护失能，未判定成功', flush=True)
                    return False
                print(f'[zero] verified {details}', flush=True)
                return True
            reason = arm.reason if not arm_ok else grip.reason
            if timed_out:
                if not protecting:
                    protecting = True
                    print(f'[zero] protecting {reason}，仍带电，停止修正并自动复查。'
                          '请避开运动范围并检查设备和急停。', flush=True)
            elif now >= next_progress:
                print(f'[zero] checking 正在确认 {now - started:.1f} 秒 / '
                      f'{cfg.zero_timeout_s:g} 秒 · {reason}', flush=True)
                next_progress = now + .25

            last_dispatch = time.perf_counter()
            if send_hold is None:
                self._send_mit_positions(zero, lock_timeout=timeout)
            else:
                send_hold(arm, protecting, timeout, gripper=zero[6])
        return False

    # -------------------------------------------------------------------------
    # Resource cleanup / 资源清理
    # -------------------------------------------------------------------------

    def _disable_and_close(self) -> None:
        """Disable the motors and close MotorBridge resources.
        失能电机并关闭 MotorBridge 资源。"""

        if self.controller is not None:
            acquired = self._try_acquire_io_lock(
                self._IO_LOCK_SHUTDOWN_TIMEOUT_S
            )

            if acquired:
                try:
                    self.controller.disable_all()
                    self.disable_succeeded = True
                    print(
                        "[Disable / 失能] All motors disabled / "
                        "所有电机已失能"
                    )
                except Exception as error:
                    self.last_error = error
                    print('[zero] fault 失能指令失败，请检查硬件急停', flush=True)
                    print(
                        f"[Disable / 失能] disable_all failed: {error}"
                        f" / disable_all 失败：{error}"
                    )
                finally:
                    self.io_lock.release()
            else:
                self.last_error = TimeoutError('失能时 I/O 锁超时')
                print('[zero] fault 无法发送失能指令，请检查硬件急停', flush=True)
                print(
                    "[Disable / 失能] io_lock unavailable "
                    "(communication may be stuck), "
                    "skipping disable_all / "
                    "io_lock 不可用（通信可能卡住），"
                    "跳过 disable_all"
                )

        for motor in self.motors:
            try:
                motor.close()
            except Exception:
                pass

        self.motors.clear()

        if self.controller is not None:
            try:
                self.controller.shutdown()
            except Exception:
                pass

            try:
                self.controller.close()
            except Exception:
                pass

        self.controller = None

    @property
    def is_stopped(self) -> bool:
        return self.shutdown_done_event.is_set()

    def wait_until_stopped(
        self,
        timeout: float | None = None,
    ) -> bool:
        return self.shutdown_done_event.wait(timeout)
