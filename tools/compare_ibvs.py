"""Hardware-free planar eye-in-hand benchmark. Run with python -m tools.compare_ibvs.

The camera moves with a simulated translating stage, with fixed orientation
and a unit Jacobian. A CSV optionally supplies frame timing only. Pixel
positions must be rendered again for each controller's own camera trajectory.
This does not exercise the detector, arm dynamics or real stopping distances.
"""
import argparse
import csv
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import median
from queue import SimpleQueue
from threading import Lock
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml

from robot_follow.configuration.follow import FollowConfiguration
from robot_follow.control import servo
from robot_follow.control.components import ServoComponents
from robot_follow.control.guards import apply_stationary_joint_hold, pause_runtime_workspace
from robot_follow.perception.palm_identity import Palm, PalmIdentity
from robot_follow.runtime.control import RunControl
from robot_follow.runtime.observation import TargetObservation

ROOT = Path(__file__).resolve().parents[1]
# Local Gemini 305 calibration, 640 x 480.
FOCAL = np.array([370.24, 370.10])
CENTRE = np.array([320.43, 241.25])
NOMINAL = .35
DT = .01


def image_target(pixel, depth, *, hands=1):
    """Encode a normalized image error for the existing proportional stage.

    XY velocity before limiting is gain * NOMINAL * (pixel - centre) / focal.
    Z error is always zero. The range cutoff is for simulation only.
    """
    if (np.shape(pixel) != (2,) or hands != 1 or depth is None or not .20 < depth < 1.50
            or not np.all(np.isfinite(pixel)) or not (0 <= pixel[0] < 640 and 0 <= pixel[1] < 480)):
        return None
    return np.r_[NOMINAL * (np.asarray(pixel) - CENTRE) / FOCAL, NOMINAL]


def feedforward(history, compensate, settings):
    """Ablation: identical three-frame velocity estimate, with/without stage motion."""
    if len(history) != 3:
        return np.zeros(2)
    (t0, a, q0), _, (t1, b, q1) = history
    if not t0 < history[1][0] < t1 or t1 - t0 > 2 * settings.target_stale_s:
        return np.zeros(2)
    delta = b - a
    if compensate:
        delta = delta + (q1 - q0)
    velocity = delta / (t1 - t0)
    if np.linalg.norm(velocity) < settings.ff_kf_deadband_off:
        return np.zeros(2)
    return np.clip(velocity, -settings.ff_max_vel, settings.ff_max_vel)



def frame_timing(path):
    """Read a sequence of exposure-to-control delays and arrival intervals."""
    times = []
    previous = None
    with path.open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['following'] != '1':
                previous = None
                continue
            if row['visible'] != '1' or not row['obs_time']:
                continue
            now, stamp = float(row['host_time']), float(row['obs_time'])
            if previous is not None and stamp == previous[1]:
                continue
            if previous is not None and 0 < now - previous[0] <= .12 and 0 <= now - stamp <= .12:
                times.append((max(1, round((now - previous[0])/DT)), now - stamp))
            previous = now, stamp
    if not times:
        raise ValueError('No usable camera timing samples')
    return times


class Stage:
    """Virtual Cartesian mechanism. No connection or device interface."""
    def __init__(self):
        self.q = np.zeros(6)
        self.actual = self.q.copy()
        self.speed = self.q.copy()

    def is_stopping(self):
        return False

    def get_command_pos(self):
        return self.q.copy()

    def joint_vel_cmd(self, velocity):
        self.speed[:] = velocity

    def hold(self):
        self.speed.fill(0.)


@dataclass(frozen=True)
class Scenario:
    half: float = .48       # seconds between direction changes
    amplitude: float = .10
    lag: float = .04        # first-order stage lag, seconds
    noise: float = 1.5      # pixels per axis
    latency: float = .04
    depth: float = NOMINAL
    axis: int = 0
    # None supplies exposure timestamps. Otherwise the host timestamps
    # frames this many seconds after exposure, before detector latency.
    transport: float | None = None


def run(case, mode='current', gain=2.1, timing=None, *, path=None, diagnostics=None, missing_frames=()):
    """Simulate a hand path in metres with optional one-based detection dropouts."""
    cfg = FollowConfiguration()
    profile = cfg.load_follow_cfg(ROOT / 'config/follow.yaml')
    for key, values in yaml.safe_load((ROOT / 'config/follow_gemini305.yaml').read_text()).items():
        profile[key].update(values)
    cfg.apply_follow_cfg(profile)
    settings = servo.ServoSettings.from_configuration(cfg)
    image = mode in ('ibvs', 'ibvs_relative', 'ibvs_compensated')
    if settings.ctrl_rate != DT or not (image or mode in ('current', 'no_ff')):
        raise ValueError('Expected a 100 Hz profile and known control mode')
    if image and not (np.isfinite(gain) and gain > 0):
        raise ValueError('Image gain must be positive')
    follow = profile['follow']
    gains = np.array([follow['gain_x'], follow['gain'], follow['gain']])
    if image:
        # Synthetic single-hand input only. Never modify the production profile.
        gains = np.array([gain, gain, 0.])
        settings = replace(settings, kf_enable=False, vel_feedforward=0.,
                           position_deadband=4*NOMINAL/FOCAL.mean(), deadband_hysteresis=1.4)
    elif mode == 'no_ff':
        settings = replace(settings, vel_feedforward=0.)

    stage, obs, identity = Stage(), TargetObservation(), PalmIdentity()
    parts = ServoComponents.from_configuration(cfg, bearing_depth=True)
    rng = np.random.default_rng(305)
    frames = timing or [(4, case.latency)]
    n = round((.4 + 5*case.half + 1.5)/DT)
    t = np.arange(n)*DT
    phase = np.clip((t-.4)/case.half, 0., 5.)
    hand = np.zeros((n, 2))
    hand[:, case.axis] = case.amplitude * (1. - 2.*abs((phase+.5) % 2. - 1.))
    if path is not None:
        hand = np.asarray(path(t), dtype=float)
        if hand.shape != (n, 2) or not np.isfinite(hand).all():
            raise ValueError('Expected one finite XY hand position per tick')
    # With a stationary hand, apply an independent lateral stage displacement
    # over 120 ms. The observed camera pose includes this perturbation.
    disturbance = np.zeros(n)
    if path is None and not case.amplitude:
        disturbance = .04 * np.clip((t-.4)/.12, 0., 1.)
    history = deque(maxlen=3)
    position = np.zeros((n, 3))
    velocity = np.zeros((n, 3))
    step = frame = next_frame = 0
    smooth = derivative = previous = None

    def clock():
        return 10. + step*DT

    def tick():
        nonlocal step, frame, next_frame, smooth, derivative, previous
        if step >= n:
            return True
        i = step
        step += 1
        if i:
            stage.q += DT*stage.speed
            stage.actual += (stage.q-stage.actual) * min(1., DT/max(case.lag, DT))
            bump = disturbance[i] - disturbance[i-1]
            stage.actual[case.axis] += bump
            stage.q[case.axis] += bump
        position[i] = stage.actual[:3]
        velocity[i] = stage.speed[:3]
        if i != next_frame:
            return False
        delay = frames[frame % len(frames)][1]
        frame += 1
        next_frame += frames[frame % len(frames)][0]
        exposure = max(0., i-(delay + (case.transport or 0.))/DT)
        j = int(exposure)
        k = min(i, j+1)
        q = position[j] + (exposure-j)*(position[k]-position[j])
        target_xy = hand[j] + (exposure-j)*(hand[k]-hand[j])
        z = case.depth-q[2]
        pixel = CENTRE + FOCAL*(target_xy-q[:2])/z + rng.normal(0., case.noise, 2)
        stamp = clock()-delay
        p = Palm(0, pixel/640., .055/z, 'Left', z)
        identity.select([p], 1, stamp)
        raw = np.r_[(pixel-CENTRE)*z/FOCAL, z]
        if image:
            target = image_target(pixel, z)
            if target is None:
                history.clear()
            elif mode != 'ibvs':
                history.append((stamp, target[:2].copy(), q[:2]))
                # Add the velocity before the shared servo limiter, expressed
                # as an equivalent offset through the same proportional stage.
                target[:2] += feedforward(history, mode == 'ibvs_compensated', settings)/gain
        else:
            # Same One Euro pixel smoothing as PalmTracker, using the synthetic clock.
            if previous is None:
                smooth, derivative = pixel.copy(), np.zeros(2)
            else:
                delta = max(.001, stamp-previous)
                derivative += ((pixel-smooth)/delta - derivative)/(1+1/(2*np.pi*delta))
                smooth += (pixel-smooth)/(1+1/(2*np.pi*delta*(1+.02*abs(derivative))))
            previous = stamp
            target = np.r_[(smooth-CENTRE)*z/FOCAL, z]
        track = None if target is None else dict(x3d=target[0], y3d=target[1], z3d=target[2],
                                                 lost=0, measured_palm=p, measured_point=raw)
        if frame in missing_frames:
            track = None
        obs.publish(track, observed_at=stamp, arrived_at=stamp, published_at=clock(),
                    hardware_time=case.transport is None)
        return False

    ctx = servo.ServoContext(
        stop_ctrl=SimpleNamespace(is_set=tick, wait=lambda _: None), web_control=False,
        web_commands=SimpleQueue(), lock=Lock(), control=RunControl(following=True),
        follow_enabled=True, robot=stage, servo_state=parts.state, observation=obs,
        near_limit_home=False, home_joint_pos=np.zeros(6), feedback_hz=100,
        feedback_sampler=SimpleNamespace(snapshot=lambda: dict(time=clock(), read_ms=.5,
                                        actual=stage.actual.copy(), command=stage.q.copy())),
        control_status=dict(joint_speed=0., active=False, error=''), axis_q_gate=parts.axis_noise,
        kf=parts.target_filter, fast_start=parts.fast_start, slow_follow=parts.slow_follow,
        desired_depth=NOMINAL, lead_gate=parts.lead, t_tcp_camera=np.eye(4),
        lambda_gain_xyz=gains, desired_rotation=np.eye(3), max_vel_cart=follow['max_vel'],
        static_vel_hold=parts.static_hold, stationary_joint_hold=follow['stationary_joint_hold'],
        stationary_joint_hold_active=[False],
        diag_recorder=SimpleNamespace(log=diagnostics.append) if diagnostics is not None else None,
        live_publisher=None,
        compute_tcp_fk_and_jacobian=lambda _, q: (np.array([.12,.08,.36])+q[:3], np.eye(3), np.eye(6)),
        pause_outside_workspace=pause_runtime_workspace,
        apply_stationary_joint_hold=apply_stationary_joint_hold, table_safety_enabled=True,
        stabilize_palm=not image, allow_new_palm_position=True,
        palm_stop_transport_s=follow.get('palm_stop_transport_ms', 0.) * .001)
    with patch.object(servo, 'time', SimpleNamespace(monotonic=clock)):
        servo._run_servo_loop(ctx, settings)
    if not ctx.control.following or '异常' in ctx.control_status['error']:
        raise RuntimeError(ctx.control_status['error'])
    return t, hand, position, velocity


def metrics(case, trace):
    t, hand, position, velocity = trace
    turns = .4 + (.5+np.arange(5))*case.half
    moving = (t >= turns[0]) & (t < turns[-1])
    actual = np.gradient(position[:, case.axis], DT)
    delays = []
    for i, turn in enumerate(turns):
        sign = (-1)**i
        outgoing = (t > turn - case.half) & (t < turn) & (actual*sign > .015)
        hits = np.flatnonzero((t >= turn-1e-8) & (t < turn+case.half) & (actual*sign < -.015))
        # Charge a full half-period for a missed stroke, not a zero-delay turn.
        delays.append(t[hits[0]]-turn if outgoing.any() and len(hits) else case.half)
    error = np.linalg.norm(hand-position[:, :2], axis=1)
    tail = t > t[-1]-.5
    return dict(turn_ms=round(1000*np.median(delays)) if case.amplitude else None,
                mean_mm=round(float(1000*error[moving].mean()), 2),
                end_mm=round(float(1000*error[tail].mean()), 2),
                rest_swing_mm=round(float(1000*np.ptp(position[tail, case.axis])), 2),
                peak_m_s=round(float(np.max(np.abs(velocity))), 3))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--timing-log', type=Path, help='Optional local servo CSV, timing only')
    parser.add_argument('--windows', type=int, default=1,
                        help='Report medians for evenly spaced starting frames in the timing log')
    args = parser.parse_args()
    timing = frame_timing(args.timing_log) if args.timing_log else None
    if args.windows < 1 or args.windows > (len(timing) if timing else 1):
        parser.error('Select a positive number of windows within the available frame timings')
    windows = [None]
    if timing:
        windows = [timing[i:] + timing[:i] for i in (len(timing)*j//args.windows for j in range(args.windows))]
    for case in (Scenario(), Scenario(half=.32, amplitude=.08), Scenario(axis=1),
                 Scenario(lag=.08, noise=2.5), Scenario(amplitude=0., noise=0.)):
        print(case)
        for mode, gain in [('current', 2.1), ('no_ff', 2.1), ('ibvs', 2.1), ('ibvs', 4.),
                           ('ibvs', 6.), ('ibvs', 8.), ('ibvs_relative', 2.1), ('ibvs_compensated', 2.1)]:
            runs = [metrics(case, run(case, mode, gain, window)) for window in windows]
            summary = {k: median(r[k] for r in runs) for k, value in runs[0].items() if value is not None}
            print(mode, gain, summary)
