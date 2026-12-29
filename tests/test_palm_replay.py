"""Replay compact, image-free Gemini 305 candidate and valid-range recordings."""
import csv
import json
from pathlib import Path
import unittest

import numpy as np

from robot_follow.control.palm_continuity import PalmContinuity
from robot_follow.control.target_filter import BearingDepthEKF
from robot_follow.perception.palm_identity import Palm, PalmIdentity


def recording(name):
    with (Path(__file__).parent / 'fixtures' / 'palm' / (name + '.csv')).open() as stream:
        return list(csv.DictReader(stream))


def replay(rows, *, distractor=None):
    identity, guard = PalmIdentity(), PalmContinuity()
    ekf = BearingDepthEKF(q=1.5, r_xy=.0025, r_z=.004)
    previous = 0.
    accepted, holds, releases = set(), set(), []
    for row in rows:
        frame, now = int(row['frame']), float(row['time_s'])
        palms = []
        for index, x, y, span, side, depth in json.loads(row['candidates']):
            if distractor == 'opposite' and frame >= 1658:
                side = 'Right'
            palm = Palm(index, np.array([x, y]), span, side, depth, image_height=.75)
            if distractor == 'texture':
                palm.texture = np.array([1., 0.] if frame < 1658 else [0., 1.])
            palms.append(palm)
        identity.recovery_palm = guard.recovery_palm
        identity.recovery_rival = guard.rival_track
        index = identity.select(palms, int(row['detected']), now)
        if row['following'] != '1':
            guard.reset()
            ekf.reset()
            previous = now
            continue
        palm = identity.target if index is not None else None
        point = None
        if palm is not None and row['depth_m'] and row['u'] and row['v']:
            z = float(row['depth_m'])
            pixel = np.array([float(row['u']), float(row['v'])])
            if .14 < z < .85 and np.linalg.norm(640 * palm.xy - pixel) < 12:
                point = np.r_[(palm.xy - [.5, .375]) * z * 640 / 380, z]
        dt = now - previous
        velocity = ekf.velocity()
        predicted = ekf.position() + velocity * np.clip(dt, 0., .08) if ekf.initialized else None
        ok = guard.observe(point, palm, identity.other, frame, now, velocity,
                           fresh=point is not None, predicted=predicted, ambiguous_palms=identity.ambiguous_palms)
        if guard.holding:
            holds.add(frame)
        if point is not None and ok:
            if guard.resumed:
                releases.append(frame)
                ekf.reset()
            ekf.update(point, np.clip(dt, 0., .5))
            accepted.add(frame)
            previous = now
    return accepted, holds, releases


class ArchivedPalmTests(unittest.TestCase):
    def test_011807_only_the_overlapping_frame_holds(self):
        accepted, holds, releases = replay(recording('011807-crossing'))
        # 200 is a single right hand, 201 overlaps, 202 is a single left hand.
        self.assertEqual(holds, {201})
        self.assertEqual(releases, [200, 202])
        self.assertEqual(accepted, set(range(181, 211)) - holds)

    def test_044311_first_valid_single_after_a_pair_and_after_a_substitution(self):
        rows = recording('044311')
        accepted, holds, _ = replay(rows)
        self.assertTrue(set(range(598, 656)) <= holds)
        self.assertTrue(set(range(656, 687)) <= accepted)
        self.assertTrue(set(range(689, 703)) <= holds)
        self.assertIn(703, accepted)
        before = [r for r in rows if int(r['frame']) <= 995]
        owner = [r for r in rows if 60 <= int(r['frame']) <= 65]
        for i, row in enumerate(owner, 1):
            before.append(dict(row, frame=str(995 + i),
                               time_s=float(before[-1]['time_s']) + .045))
        accepted, _, releases = replay(before)
        self.assertEqual(releases[-1], 996)
        self.assertEqual({i for i in accepted if i > 995}, set(range(996, 1002)))

    def test_044848_displaced_return_and_substitutions(self):
        rows = recording('044848')
        accepted, holds, releases = replay(rows)
        self.assertEqual(releases, [1674, 1708])
        self.assertEqual(holds, set(range(1665, 1674)))
        self.assertTrue({1674, 1708, 1820} <= accepted)
        for substitute in ('opposite', 'texture'):
            with self.subTest(substitute=substitute):
                self.assertEqual(replay(rows, distractor=substitute), (accepted, holds, releases))
