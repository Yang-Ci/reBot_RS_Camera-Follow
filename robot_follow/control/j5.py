"""J5 checks on measured feedback. No CAN transactions or motor commands here."""
import math


class J5Fault(RuntimeError):
    """Motion must not resume from a gesture or another start command."""


def check_j5_home(actual, goal):
    measured = math.degrees(actual[4])
    target = math.degrees(goal[4])
    if not math.isfinite(measured - target) or abs(measured - target) > 2.:
        raise J5Fault(f'J5 未到达 HOME，目标 {target:.2f}°，反馈 {measured:.2f}°，'
                      f'偏差 {measured-target:+.2f}°，禁止跟随')


class J5TrackingGuard:
    """Use fresh, paired SDK samples, never compare feedback to a future target."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.since = self.last = None

    def check(self, sample):
        stamp = sample['time']
        actual = math.degrees(sample['actual'][4])
        cmd = math.degrees(sample['command'][4])
        error = abs(actual - cmd)
        fault = sample.get('j5_fault_code')
        if not fault and error < 20.:
            if error < 10.:
                self.reset()
                return
            # Repeated frames cannot extend the confirmation period. A gap
            # cannot count as evidence of continuous divergence.
            if self.last is None or stamp < self.last or stamp - self.last > .060:
                self.since = stamp
            self.last = stamp
            if stamp - self.since < .150:
                return
        raise J5Fault(f"J5 跟随异常，指令 {cmd:.2f}°，反馈 {actual:.2f}°，偏差 {error:.2f}°，"
                      f"故障码 {fault if fault is not None else '未知'}，"
                      f"反馈扭矩 {sample.get('j5_torque_nm', '未知')} Nm，"
                      f"MOS 温度 {sample.get('j5_mos_c', '未知')} °C")
