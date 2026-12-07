"""Offline Adam fit for Gemini 305. Run python -m tools.tune_palm_filter --help."""
import argparse
import csv
from pathlib import Path

import numpy as np

from robot_follow.perception.palm_stabilizer import PalmStabilizer


BASELINE = np.array([2., .21])
LOW = np.array([.8, .12])
# At 30 FPS preserve immediate response to displacements of 9 mm or more.
HIGH = np.array([4., .27])


def noise_windows(paths):
    """Detrend short, low-motion stretches of measured RGB-D hand frames."""
    windows = []
    for path in paths:
        block = []
        previous = None
        with path.open(newline='') as stream:
            for row in csv.DictReader(stream):
                t = float(row['obs_time'])
                measured = row['hand_source'] == 'rgb' and row['depth_status'] == '有效'
                if not measured or previous is None or not 0 < t - previous < .12:
                    block.clear()
                previous = t
                if not measured:
                    continue
                z = float(row['depth_raw_m'])
                # Gemini 305 measured 640x480 intrinsics, approximate pinhole projection.
                xyz = [(float(row['u']) - 320.43)*z/370.24, (float(row['v']) - 241.25)*z/370.10, z]
                block.append([t, *xyz])
                if len(block) == 10:
                    data = np.asarray(block)
                    elapsed = data[:, 0] - data[0, 0]
                    design = np.column_stack((np.ones(10), elapsed))
                    coeff = np.linalg.lstsq(design, data[:, 1:], rcond=None)[0]
                    noise = data[:, 1:] - design @ coeff
                    if np.linalg.norm(coeff[1]) < .06 and np.max(np.linalg.norm(noise, axis=1)) < .008:
                        windows.append(noise)
                    block.clear()
    if not windows:
        raise ValueError('No low-motion RGB-D windows in supplied logs')
    return windows


def make_cases(windows, seed):
    """Known stop, start and reverse trajectories with replayed log residuals."""
    rng = np.random.default_rng(seed)
    cases = []
    for hz in (30, 60):
        t = np.arange(hz * 4) / hz
        for speed in (.08, .16, .30):
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            distance = speed * (np.clip(t-1, 0, .9) - np.clip(t-1.9, 0, .9))
            truth = distance[:, None] * axis
            indices = rng.integers(len(windows), size=(len(t)+9)//10)
            noise = np.concatenate([windows[i] for i in indices])[:len(t)]
            cases.append((hz, t, truth, truth + noise, speed, axis))
    return cases


def metrics(params, case):
    hz, t, truth, observations, speed, axis = case
    smooth = PalmStabilizer(*params)
    out = np.array([smooth.update(point, i, t[i]) for i, point in enumerate(observations)])
    error = out - truth
    still = ((t > .1) & (t < 1)) | (t > 2.95)
    moving = (t > 1) & (t < 2.8)
    # Estimate delay from the along-track error in the first 200 ms of each leg.
    events = ((t > 1) & (t <= 1.2)) | ((t > 1.9) & (t <= 2.1))
    direction = np.where(t[events] <= 1.2, 1., -1.)
    lag_ms = np.mean(-direction * (error[events] @ axis)) * 1000 / speed
    def rms_mm(mask):
        return 1000*np.sqrt(np.mean(np.sum(error[mask]**2, axis=1)))
    return np.array([rms_mm(still), rms_mm(moving), lag_ms])


def objective(params, cases):
    return np.mean([still + moving + .05*abs(delay)
                    for still, moving, delay in (metrics(params, case) for case in cases)])


def fit(cases):
    # Adam on log parameters; symmetric differences include the causal filter history.
    x = np.log(BASELINE)
    moment = np.zeros(2)
    variance = np.zeros(2)
    step = .002
    best, best_loss = x.copy(), objective(np.exp(x), cases)
    for iteration in range(1, 51):
        gradient = np.array([(objective(np.exp(x+d), cases) - objective(np.exp(x-d), cases))/(2*step)
                             for d in np.eye(2)*step])
        moment = .9*moment + .1*gradient
        variance = .999*variance + .001*gradient**2
        x -= .045*(moment/(1-.9**iteration))/(np.sqrt(variance/(1-.999**iteration)) + 1e-8)
        x = np.clip(x, np.log(LOW), np.log(HIGH))
        loss = objective(np.exp(x), cases)
        if loss < best_loss:
            best, best_loss = x.copy(), loss
    return np.exp(best)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', nargs='+', required=True, type=Path, help='Gemini 305 hand CSVs')
    parser.add_argument('--validate', nargs='+', required=True, type=Path, help='separate hand sessions')
    args = parser.parse_args()
    if {p.resolve() for p in args.train} & {p.resolve() for p in args.validate}:
        parser.error('training and validation files must be separate')
    train, valid = noise_windows(args.train), noise_windows(args.validate)
    training_cases = [case for case in make_cases(train, 113) if case[0] == 60]
    params = np.round(fit(training_cases), 4)
    cases = make_cases(valid, 247)
    print('train/validation noise windows:', len(train), len(valid))
    print('cutoff_hz, full_speed_mps:', *params)
    print('Hz / params / stationary RMS mm / moving RMS mm / signed event lag ms')
    for hz in (30, 60):
        for label, setting in [('original', BASELINE), ('adam', params)]:
            scores = [metrics(setting, case) for case in cases if case[0] == hz]
            print(hz, label, *np.mean(scores, axis=0).round(3))


if __name__ == '__main__':
    main()
