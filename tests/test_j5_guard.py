"""Reproduce the J5 divergence using only recorded angles and sample times."""
import math
import unittest

from robot_follow.control.j5 import J5Fault, J5TrackingGuard
from robot_follow.control.table_safety import feedback_error


class J5Tests(unittest.TestCase):
    def setUp(self):
        self.guard = J5TrackingGuard()

    def check(self, stamp, target=-54., actual=-43., now=None):
        sample = dict(time=stamp, read_ms=0., command=[0.]*4+[math.radians(target), 0.],
                      actual=[0.]*4+[math.radians(actual), 0.])
        return feedback_error(sample, now if now is not None else stamp, j5_guard=self.guard)

    def test_sustained_error_trips_before_original_40_degree_limit(self):
        for i in range(15):
            self.assertEqual(self.check(41.09 + i * .01), '')
        with self.assertRaisesRegex(J5Fault, 'J5 跟随异常'):
            self.check(41.241, -53.88, -43.07)

    def test_immediate_large_divergence(self):
        with self.assertRaisesRegex(J5Fault, 'J5'):
            self.check(41.54, -68.13, -47.07)

    def test_brief_reversal_repeated_sample_and_gap_do_not_trip(self):
        self.check(1.)
        self.check(1., now=1.2)
        self.check(1.24)
        self.check(1.29)
        self.check(1.34)
        self.check(1.38, -45., -43.)
        self.check(1.42)
        self.assertIn('过期', self.check(1.45, -70., -43., now=2.))
