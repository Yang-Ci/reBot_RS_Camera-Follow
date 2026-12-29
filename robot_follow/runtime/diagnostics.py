#!/usr/bin/env python3
"""低阻塞 CSV 诊断记录：控制线程只入队，后台线程批量写盘。"""

import csv
import math
import queue
import threading
import time


J5_FIELDS = ("j5_fault_code", "j5_status_code", "j5_torque_nm", "j5_mos_c")

DIAG_FIELDS = [
    "host_time", "dt_s", "seq", "new_obs", "following", "visible", "frozen",
    "kf_valid", "ff_moving", "hold_latch", "slow_active", "static_hold",
    "lead_weight",
    "lead_raw_s", "lead_s", "obs_age_ms", "processing_ms", "ctrl_work_ms",
    "overrun", "error_norm", "target_x", "target_y", "target_z",
    "kv_x", "kv_y", "kv_z", "compensated_palm_speed", "stationary_joint_hold",
    "joint_speed", "q_cmd_valid", "q_cmd_1", "q_cmd_2", "q_cmd_3",
    "q_cmd_4", "q_cmd_5", "q_cmd_6", "kf_q_scale_x", "kf_q_scale_y",
    "kf_q_scale_z", "ff_taper_now", "ff_approach_speed", "ff_scale",
    "fb_valid", "fb_time", "fb_age_ms", "fb_read_ms", "fb_rate_hz", "tracking_err_max",
    "q_act_1", "q_act_2", "q_act_3", "q_act_4", "q_act_5", "q_act_6",
    "q_fb_cmd_1", "q_fb_cmd_2", "q_fb_cmd_3", "q_fb_cmd_4", "q_fb_cmd_5",
    "q_fb_cmd_6", "hw_time_used", "error",
    "obs_time", "obs_x", "obs_y", "obs_z", "palm_input_x", "palm_input_y", "palm_input_z", "fb_source",
    "gripper_cmd_deg", "gripper_closed_deg", "gripper_open_deg",
    "obs_bridged", "obs_stale", "frame_id", "hand_mode", "hand_source", "depth_source", "depth_status", "motion_mode",
    *(f"{name}_{i}" for name in ("qd_cmd_rad_s", "qd_motor_rad_s") for i in range(1, 7)),
    "identity_decision", "identity_reject_count", "identity_match_count", "identity_age_ms",
    "palm_brake_scale", "optical_flow_speed_scale", "lateral_weight", "lateral_reversing", "image_xy_active", "palm_stopped", "palm_moving_xy", "stop_score",
    "identity_owner_similarity", "identity_return_moving", *J5_FIELDS,
    "solo_follow", "in_deadband", "ring_chase", "ring_edge", "ring_error_xy_m", "ring_owner_matched",
    "detected_hands", "recomputed", "ring_chase_target",
    "trajectory_height_m", "trajectory_projection_rad_s", "wrist_orientation_error_deg",
]


HAND_FRAME_FIELDS = ("detected_hands", "identity_state", "frame_id", "obs_time", "hand_mode", "hand_source", "u", "v",
                     "depth_center_m", "depth_raw_m", "depth_source", "depth_status",
                     "following", "motion_at_capture", "motion_detail", "candidate_palms", "selected_index", "visual_track",
                     "backend", "vision_fps", "grab_ms", "detect_ms", "post_ms")


class DiagnosticRecorder:
    def __init__(self, path, queue_size=8192, *, fields=DIAG_FIELDS):
        self.fields = fields
        self.path = str(path)
        self.queue = queue.Queue(maxsize=max(128, int(queue_size)))
        self.dropped = 0
        self.written = 0
        self.error = ""
        self._stop = threading.Event()
        self._thread = None
        self._file = None
        self._writer = None

    def start(self):
        if self._thread is not None:
            return self
        self._file = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._file, fieldnames=self.fields,
                                     extrasaction="ignore")
        self._writer.writeheader()
        self._file.flush()
        self._thread = threading.Thread(target=self._run, name="diag-writer",
                                        daemon=True)
        self._thread.start()
        return self

    def log(self, row):
        if self._thread is None or self._stop.is_set():
            return
        try:
            self.queue.put_nowait(row)
        except queue.Full:
            self.dropped += 1

    def _run(self):
        pending = []
        last_flush = time.monotonic()
        try:
            while not self._stop.is_set() or not self.queue.empty():
                try:
                    pending.append(self.queue.get(timeout=0.10))
                except queue.Empty:
                    pass
                now = time.monotonic()
                if pending and (len(pending) >= 128 or now - last_flush >= 0.05
                                or self._stop.is_set()):
                    self._writer.writerows(pending)
                    self.written += len(pending)
                    pending.clear()
                    self._file.flush()
                    last_flush = now
        except Exception as exc:  # 日志故障不得进入机械臂控制线程
            self.error = str(exc)
        finally:
            try:
                if pending:
                    self._writer.writerows(pending)
                    self.written += len(pending)
                self._file.flush()
                self._file.close()
            except Exception as exc:
                self.error = self.error or str(exc)

    def close(self):
        if self._thread is None:
            return
        self._stop.set()
        self._thread.join(timeout=5.0)
        if self._thread.is_alive():
            self.error = self.error or "诊断写盘线程退出超时"


def feedback_age_ms(snapshot, now, hz):
    """返回有效反馈年龄（ms）；缺失、未来、过期或异常样本统一返回 None。"""
    try:
        rate = float(hz)
        finished = float(snapshot["time"])
        age_s = float(now) - finished
        max_rate = 100.0 if snapshot.get("source") == "cache" else 20.0
        if (not 0.0 < rate <= max_rate or not math.isfinite(age_s)
                or age_s < 0.0 or age_s > max(1.0, 3.0 / rate)):
            return None
        return age_s * 1000.0
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


class ActualFeedbackSampler:
    """Sample joint feedback on a worker, either from SDK caches or direct reads."""

    def __init__(self, robot, hz=1.0, max_failures=3, paced=False, cached=False, log_velocity=False):
        self.log_velocity = cached and log_velocity
        self.cached = cached
        self.robot = robot
        self.paced = bool(paced and callable(getattr(robot, 'get_paced_feedback', None)))
        self.hz = float(hz)
        max_hz = 100.0 if cached else 20.0
        if not 0.0 < self.hz <= max_hz:
            raise ValueError(f"实际关节采样频率须在 (0, {max_hz:g}] Hz")
        if self.paced and not cached:
            self.hz = min(self.hz, 5.0)
        self.period_s = 1.0 / self.hz
        self.max_failures = max(1, int(max_failures))
        self.failures = 0
        self.last_error = ""
        self._lock = threading.Lock()
        self._snapshot = None
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="actual-feedback",
                                            daemon=True)
            self._thread.start()
        return self

    def sample_once(self):
        """读取实际角后立即记录内存指令角，供同点跟踪误差分析。"""
        started = time.monotonic()
        try:
            velocity = None
            if self.log_velocity:
                actual, command, stamp, velocity = self.robot.get_cached_feedback(include_velocity=True)
            elif self.cached:
                actual, command, stamp = self.robot.get_cached_feedback()
            elif self.paced:
                actual, command = self.robot.get_paced_feedback(self._stop)
            else:
                actual = self.robot.get_current_pos()
                command = self.robot.get_command_pos()
            finished = time.monotonic()
            read_ms = (finished - started) * 1000.0
            # 同步读持有与电机下发相同的锁。高频读取耗时过高时立即
            # 永久回退，避免持续挤占控制通信；不影响近限位 2Hz 保护。
            if not self.cached and not self.paced and self.hz > 2.0 and read_ms > 10.0:
                self.hz = 1.0
                self.period_s = 1.0
                print(f"[反馈] 同步读取耗时 {read_ms:.1f}ms，已回退到 1Hz", flush=True)
            actual = self._validated(actual)
            command = self._validated(command)
            snapshot = {
                "time": stamp if self.cached else finished, "read_ms": read_ms, "rate_hz": self.hz,
                "actual": actual, "command": command,
                "source": "cache" if self.cached else "direct",
            }
            if self.cached:
                read_j5 = getattr(self.robot, 'get_j5_diagnostics', None)
                if callable(read_j5):
                    values = read_j5()
                    if isinstance(values, dict):
                        snapshot.update({k: values[k] for k in J5_FIELDS if k in values})
            if velocity is not None:
                snapshot["motor_velocity"] = velocity
            with self._lock:
                self._snapshot = snapshot
                self.failures = 0
                self.last_error = ""
            return True
        except Exception as exc:
            with self._lock:
                # 读取异常后不再把旧样本标成有效；诊断空缺绝不影响控制。
                self._snapshot = None
                self.failures += 1
                self.last_error = str(exc)
                failures = self.failures
            if not self.cached and failures >= self.max_failures:
                self._stop.set()  # 连续故障后永久停用诊断，不影响伺服线程
            return False

    @staticmethod
    def _validated(values):
        import numpy as np
        array = np.asarray(values, dtype=np.float64)
        if array.shape != (6,) or not np.all(np.isfinite(array)):
            raise ValueError("实际关节反馈不是有限六维向量")
        return array.copy()

    def snapshot(self):
        with self._lock:
            if self._snapshot is None:
                return None
            if self.cached and time.monotonic() - self._snapshot["time"] > 0.040:
                return None
            return dict(self._snapshot)

    def _run(self):
        next_sample = time.monotonic()
        while not self._stop.is_set():
            self.sample_once()
            next_sample = max(next_sample + self.period_s, time.monotonic())
            self._stop.wait(max(0.0, next_sample - time.monotonic()))

    def close(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
