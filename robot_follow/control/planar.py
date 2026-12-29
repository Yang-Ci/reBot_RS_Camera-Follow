"""Fixed-camera hand displacement mapped to the robot base Y/Z plane."""
from __future__ import annotations

from dataclasses import dataclass
import os
import time

import numpy as np

from robot_follow.configuration.webcam import WEBCAM_GAIN, WEBCAM_MAX_VELOCITY
from robot_follow.control.boundary_home import check_return_position, project_velocity, workspace_limits
from robot_follow.control.hand_rings import HandRings, MAX_GAP_S, webcam_focal_px
from robot_follow.control.kinematics import (compute_damped_pseudoinverse, compute_manipulability,
                                             compute_orientation_error)
from robot_follow.control.table_safety import limit_downward_velocity
from robot_follow.control.trajectory import JointTrajectory, limit_norm


MAX_OFFSET_M = .10


@dataclass(frozen=True)
class PlanarSample:
    xy: tuple[float, float]  # Normalized, already mirrored display coordinates.
    track: object
    pinch_px: float | None = None
    landmarks: object = None
    world: object = None


class PlanarFollower:
    """Hold until a single hand supplies three new, consistent measurements."""

    def __init__(self, gripper=None, *, ready_path=None, image_size=(640, 480)):
        self.gripper = gripper
        self.ready_path = ready_path
        self.rings = HandRings()
        self.image_scale = np.array([.32, -.24])  # normalized mirrored XY to base Y/Z metres
        self.metres_per_tangent = self.image_scale * webcam_focal_px(image_size[0]) / np.asarray(image_size)
        self.ramp = JointTrajectory(response=.035, acceleration=3.)
        self.last_sequence = -1
        self.reset()

    def reset(self):
        self.ramp.reset()
        self.rings.reset()
        self.guide_center = None
        self.last_time = None
        self.last_xy = None
        self.track = None
        self.count = 0
        self.origin = self.pose = self.rotation = None
        self.delta = np.zeros(3)
        self.target_limited = False
        if self.gripper is not None:
            self.gripper.clear_observation()

    def page_active(self):
        # Only the foreground operator page renews the web controller's heartbeat.
        if self.ready_path is None:
            return True
        try:
            return 0. <= time.time() - os.stat(self.ready_path).st_mtime <= 1.
        except OSError:
            return False

    def continues(self, sample, seq, stamp):
        """Check continuity without consuming a frame published during IK."""
        return (sample is not None and self.track is not None and sample.track is self.track
                and seq == self.last_sequence + 1 and 0 < stamp - self.last_time <= MAX_GAP_S
                and all(0 <= x <= 1 for x in sample.xy)
                and np.linalg.norm(np.asarray(sample.xy) - self.last_xy) <= .12)

    def observe(self, sample, seq, stamp, now, max_age):
        """Return (anchored or ready to anchor, new frame). No prediction on loss."""
        if (sample is None or sample.track is None or
                not 0 <= now - stamp <= min(MAX_GAP_S, max_age) or
                not all(0 <= x <= 1 for x in sample.xy)):
            self.reset()
            self.last_sequence = seq
            return False, False
        if seq == self.last_sequence:
            return self.pose is not None, False
        if not self.continues(sample, seq, stamp):
            self.reset()
        xy = np.asarray(sample.xy, dtype=float)
        self.track, self.last_time, self.last_xy, self.last_sequence = sample.track, stamp, xy, seq
        self.count += 1
        if self.count < 3:
            return False, True
        if self.origin is None:
            self.origin = xy.copy()
        offset = (xy - self.origin) * self.image_scale
        self.target_limited = np.linalg.norm(offset) > MAX_OFFSET_M
        self.delta[1:] = limit_norm(offset, MAX_OFFSET_M)
        return True, True

    def velocity(self, context, settings, feedback, dt):
        q = context.robot.get_command_pos()
        tcp, rotation, jacobian = context.compute_tcp_fk_and_jacobian(context.robot, q)
        actual, _, _ = context.compute_tcp_fk_and_jacobian(context.robot, feedback['actual'])
        for point, source in ((tcp, '指令'), (actual, '反馈')):
            check_return_position(point, settings.workspace_min, settings.workspace_max,
                                  settings.workspace_radius, source)
        if self.pose is None:
            self.pose, self.rotation = tcp.copy(), rotation.copy()
        # A fixed webcam cannot see the arm catch up. Move the virtual aim
        # point by the commanded TCP displacement in the original image.
        displacement = tcp[1:] - self.pose[1:]
        self.guide_center = tuple(self.origin + displacement / self.image_scale)
        tangent = (self.delta[1:] - displacement) / self.metres_per_tangent
        self.rings.update(tangent, self.track, self.last_sequence, self.last_time)
        error = np.zeros(3)
        if self.rings.tracking:
            offset = displacement + self.rings.correction() * self.metres_per_tangent
            error[1:] = limit_norm(offset, MAX_OFFSET_M) - displacement
            error[0] = self.pose[0] - tcp[0]
        ori = compute_orientation_error(rotation, self.rotation)
        cap = min(WEBCAM_MAX_VELOCITY, context.max_vel_cart)
        gains = np.minimum(context.lambda_gain_xyz[[1, 0, 1]], WEBCAM_GAIN)
        linear = limit_norm(gains * error, cap) if np.linalg.norm(error) > .002 else np.zeros(3)
        linear[2], _ = limit_downward_velocity(linear[2], tcp[2], actual[2])
        limits = workspace_limits(tcp, actual, linear, settings)
        limits.append((np.array([0., 0., -1.]), max(0., -linear[2])))
        angular = (limit_norm(settings.k_orientation * ori, min(.20, settings.max_vel_angular))
                   if self.rings.tracking and np.linalg.norm(ori) > .01 else np.zeros(3))
        twist = np.r_[project_velocity(linear, limits), angular]
        damping = max(.02, settings.damping_base)
        manip = compute_manipulability(jacobian)
        if settings.damping_adaptive and manip < settings.manipulability_threshold:
            damping *= 1. + (settings.manipulability_threshold - manip) * 100
            twist *= max(settings.min_manipulability_speed_scale, manip / settings.manipulability_threshold)
        requested = compute_damped_pseudoinverse(jacobian, damping) @ twist
        return self.ramp.update(requested, dt, jacobian, limits, min(.50, settings.max_vel_joint), cap)

    def update_gripper(self, robot, sample, moving):
        mapper = self.gripper
        if mapper is None or not mapper.update_from_hand(sample.pinch_px, sample.landmarks, sample.world):
            return
        candidate = mapper.candidate(moving)
        if candidate is not None:
            # Limit how far one video frame can change the J7 target.
            candidate = float(np.clip(candidate, mapper.last_sent - 10., mapper.last_sent + 10.))
            robot.set_gripper_deg(candidate)
            mapper.committed(candidate)
