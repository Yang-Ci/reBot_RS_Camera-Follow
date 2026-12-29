"""Synthetic calibration for temporary, hardware-free test projects."""
import json

from robot_follow.configuration.joint_coordinates import home_reference


def calibration():
    stamp = '2026-01-01T00:00:00Z'
    return {
        'zero_changed_at': stamp, 'joint_offset_rad': [0.] * 6,
        'j1_j5_limit_shift_rad': [0.] * 5,
        'j6_travel': {'zero_changed_at': stamp, 'min_deg': -85., 'max_deg': 95.},
    }


def add_calibration(project):
    config = project / 'config'
    config.mkdir(exist_ok=True)
    data = calibration()
    (config / 'joint_offset.json').write_text(json.dumps(data))
    (config / 'home_pose.json').write_text(json.dumps({
        **home_reference(data), 'home_joint_pos': [0., .5, .5, 0., 0., 0.]}))
    return data
