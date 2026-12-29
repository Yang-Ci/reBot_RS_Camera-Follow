"""Motor-coordinate travel limits shared by the controller, HOME editor and preview."""
import math
import os
import xml.etree.ElementTree as ET
from pathlib import Path

JOINT_LIMIT_MARGIN = math.radians(10.)


def finite_vector(values, size):
    try:
        return (isinstance(values, list) and len(values) == size
                and all(type(v) in (float, int) and math.isfinite(v) for v in values))
    except OverflowError:
        return False


def j6_limits(calibration, lower, upper):
    """Use the arm's standard envelope, narrowed by measured travel if supplied."""
    if 'j6_travel' not in calibration:
        # Reassigning motor zero can invalidate the nominal travel envelope.
        if 'zero_changed_at' in calibration or 'encoder_shift_rad' in calibration:
            raise ValueError('请核实当前电机零点两侧的 J6 实测行程')
    else:
        travel = calibration['j6_travel']
        if (not isinstance(travel, dict)
                or ('zero_changed_at' in travel) != ('zero_changed_at' in calibration)
                or travel.get('zero_changed_at') != calibration.get('zero_changed_at')):
            raise ValueError('J6 行程与当前电机零点不匹配，请重新核实')
        lo, hi = travel.get('min_deg'), travel.get('max_deg')
        if not finite_vector([lo, hi], 2):
            raise ValueError('J6 实测行程无效')
        lower = max(lower, math.radians(lo))
        upper = min(upper, math.radians(hi))
    lo, hi = lower + JOINT_LIMIT_MARGIN, upper - JOINT_LIMIT_MARGIN
    if not (math.isfinite(lo) and math.isfinite(hi) and lo < 0 < hi):
        raise ValueError('J6 内收 10° 后必须能从零点向两侧移动')
    return lo, hi


def motor_limits(lower, upper, calibration):
    """Conservatively intersect the old and shifted physical envelopes of J1–J5."""
    if len(lower) != 6 or len(upper) != 6:
        raise ValueError('需要六轴关节限位')
    shifts = calibration.get('j1_j5_limit_shift_rad', [0.] * 5)
    if not finite_vector(shifts, 5):
        raise ValueError('J1–J5 限位参考角无效')
    lo, hi = list(lower), list(upper)
    for i, shift in enumerate(shifts):
        lo[i] += JOINT_LIMIT_MARGIN - min(shift, 0.)
        hi[i] -= JOINT_LIMIT_MARGIN + max(shift, 0.)
        if not (math.isfinite(lo[i]) and math.isfinite(hi[i]) and lo[i] < hi[i]):
            raise ValueError(f'J{i+1} 关节限位无效')
    lo[5], hi[5] = j6_limits(calibration, lo[5], hi[5])
    return lo, hi


def urdf_motor_limits(project, calibration):
    """Read the six revolute joints without loading Pinocchio or the CAN SDK."""
    path = os.path.expanduser(os.environ.get(
        'REBOT_URDF_PATH', str(Path(project) / 'assets/robot/description/urdf/ReBot_Arm_RS.urdf')))
    try:
        root = ET.parse(path).getroot()
        joints = [root.find(f"./joint[@name='joint{i}']/limit") for i in range(1, 7)]
        lower = [float(j.attrib['lower']) for j in joints]
        upper = [float(j.attrib['upper']) for j in joints]
    except (ET.ParseError, OSError, AttributeError, KeyError, ValueError) as exc:
        raise ValueError('无法读取机械臂 URDF 关节限位') from exc
    return motor_limits(lower, upper, calibration)
