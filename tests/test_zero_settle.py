"""Seven-drive return and web persistence with fake CAN snapshots and a virtual clock."""
from contextlib import redirect_stdout
from dataclasses import replace
import importlib
import io
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from hand_fixtures import add_calibration
from robot_follow.control.gravity_sender import GravitySender
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'web'))
from robot_process import RobotProcess
from return_events import ReturnEvents

with patch.dict(sys.modules, {'motorbridge': NS(Controller=Mock, Mode=Mock)}):
    sdk = importlib.import_module('vendor.rebot_control.rebot.controller')
    ZeroSettle = sdk.ZeroSettle


def snapshot(j, seq, angle=0., speed=0., age=.001, temp=35.):
    return NS(feedback_age_s=age, feedback_sequence=seq,
              state=NS(can_id=j, status_code=2, arbitration_id=0, fault_code=0,
                       pos=math.radians(angle), vel=math.radians(speed), t_mos=temp))


class SettleTests(unittest.TestCase):
    def setUp(self):
        self.cfg = sdk.load_config().return_zero
        self.check = ZeroSettle(self.cfg, 0., range(1, 7))

    def feed(self, seq, **kw):
        return self.check.observe([snapshot(i, seq, **kw) for i in range(1, 7)], seq * .005)

    def test_only_distinct_post_motion_feedback_advances_dwell(self):
        self.assertFalse(self.feed(1, age=.012))
        self.assertFalse(self.check.new_frame)
        for i in range(2, 62):
            self.assertFalse(self.feed(i, angle=1.))
        for i in range(62, 67):
            self.assertFalse(self.check.observe([snapshot(j, 61) for j in range(1, 7)], i * .005))
        self.assertFalse(self.check.new_frame)
        self.assertFalse(self.feed(67, angle=1.))
        for i in range(68, 132):
            ok = self.feed(i, angle=-1.)
        self.assertTrue(ok)
        self.assertFalse(self.check.residual)

    def test_mixed_frames_wait_but_invalidate_on_excursion_or_rollback(self):
        for k in range(1, 70):
            mixed = [snapshot(j, k - (j == 4)) for j in range(1, 7)]
            self.check.observe(mixed, k * .005)
            ok = self.feed(k)
        self.assertTrue(ok)
        mixed = [snapshot(j, 71 if j != 4 else 69, angle=.2 if j == 2 else 0.) for j in range(1, 7)]
        self.assertFalse(self.check.observe(mixed, .350))
        self.assertIsNone(self.check.stable_since)
        with self.assertRaisesRegex(RuntimeError, '序号回退'):
            self.feed(70)

    def test_noise_is_averaged_but_motion_and_invalid_samples_never_pass(self):
        for pattern, expected in (
                (lambda i: dict(speed=2. * (-1)**i), True),
                (lambda i: dict(speed=1.4), False),
                (lambda i: dict(angle=.06 * (-1)**i), False),
                (lambda i: dict(angle=float('nan')), False),
                (lambda i: dict(speed=float('inf')), False)):
            self.check = ZeroSettle(self.cfg, 0., range(1, 7))
            try:
                results = [self.feed(i, **pattern(i)) for i in range(1, 100)]
            except RuntimeError as exc:
                self.assertIn('100 ms', str(exc))
                self.assertFalse(expected)
            else:
                self.assertEqual(any(results), expected)

    def test_wrong_id_status_trip_and_fault_code_are_errors(self):
        for field, value in (('can_id', 5), ('status_code', 0), ('arbitration_id', 1 << 16),
                             ('fault_code', 16)):
            samples = [snapshot(j, 1) for j in range(1, 7)]
            setattr(samples[3].state, field, value)
            with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, 'J4'):
                self.check.observe(samples, .02)

    def test_bad_configuration_never_reaches_motion(self):
        for key, value in [('zero_speed_deg_s', float('nan')), ('zero_span_deg', -1.),
                           ('zero_tolerance_deg', True), ('zero_timeout_s', .3),
                           ('settle_time_s', 0.), ('max_speed_deg_s', 0.),
                           ('min_time_s', float('inf')), ('thermal_max_speed_deg_s', 'fast')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                replace(self.cfg, **{key: value})

    def test_static_support_trim_is_bounded_and_stops_in_protection(self):
        sender = object.__new__(GravitySender)
        base = np.array([1., -4., 8., 2., 1., -1.])
        gains = np.full(6, 50.)
        sender.last_sent = (np.zeros(6), base, gains, np.ones(6))
        sender.return_fallback = None
        sender._send_packet = Mock()
        send = sender.zero_holder()
        check = NS(cfg=self.cfg, angles=[0., -1.3, 1.2, 1.4, 0., 0.], speeds=[0.] * 6,
                   new_frame=True, start=0., last_valid=.15, dt=.01, NEAR_ZERO_DEG=1.5)
        for _ in range(220):
            send(check, False, .1)
        joints, _, position, torque, _, _ = sender._send_packet.call_args.args
        self.assertEqual(len(joints), 7)
        np.testing.assert_array_equal(position, np.zeros(6))
        cap = np.minimum(.25 * abs(base), gains * math.radians(.55))
        np.testing.assert_allclose((base - torque)[1:4], (np.sign(base) * cap)[1:4])
        np.testing.assert_array_equal(torque[[0, 4, 5]], base[[0, 4, 5]])
        check.angles = [-q for q in check.angles]
        send(check, True, .1, gripper=.37)
        np.testing.assert_array_equal(sender._send_packet.call_args.args[3], torque)
        self.assertEqual(sender._send_packet.call_args.args[0][6], .37)


class FakeReturn:
    """Exercise the real shutdown worker without opening a motor or sleeping."""
    def __init__(self, *, position=None):
        self.arm = sdk.ReBotRSMITController(sdk.load_config())
        self.arm.controller = self.bridge = Mock()
        self.time = 0.
        self.angles = position or [-10., 25., 30., 5., 5., -1., 18.]
        self.arm.command_positions[:] = [math.radians(q) for q in self.angles]
        self.seq = [0] * 7
        self.commands = []
        self.change = lambda j, sample: None
        self.register_fault = lambda j: 0
        for j in range(1, 8):
            self.arm.motors.append(NS(
                send_mit=lambda *args, j=j: self.send(j, *args),
                get_state_snapshot=lambda j=j: self.sample(j),
                get_state=lambda j=j: NS(fault_code=self.register_fault(j), t_mos=35.),
                robstride_get_param_f32=lambda *args, j=j, **kw: math.radians(self.angles[j - 1]),
                close=Mock()))

    def send(self, j, position, velocity, kp, kd, torque):
        self.seq[j - 1] += 1
        self.angles[j - 1] = math.degrees(position)
        if j == 7:
            self.commands.append((self.time, self.angles.copy()))

    def sample(self, j):
        sample = snapshot(j, self.seq[j-1], self.angles[j-1])
        self.change(j, sample)
        return sample

    def wait(self, dt):
        self.time += dt
        if self.time > 25.:
            raise RuntimeError('test watchdog')

    def run(self, *, thermal=False):
        clock = NS(monotonic=lambda: self.time, perf_counter=lambda: self.time, sleep=self.wait)
        stream = io.StringIO()
        with patch.object(sdk, 'time', clock), redirect_stdout(stream):
            self.arm.request_stop(wait=True, thermal=thermal)
        self.bridge.disable_all.assert_called_once()
        log = stream.getvalue()
        if 'test watchdog' in log:
            raise AssertionError('return did not terminate')
        return log


class VerifiedReturnTests(unittest.TestCase):
    def setUp(self):
        self.drive = FakeReturn()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        project = Path(tmp.name)
        add_calibration(project)
        self.web = RobotProcess(project)
        self.web.gravity_calibration = self.web.homes.calibration_id()
        self.web.log_path = project / 'sim.log'
        self.web.homes.validate = Mock(return_value={'id': 'saved'})

    def save(self, log, expected=False, code=0):
        self.web.log_path.write_text(log)
        self.web.homes.validate.reset_mock()
        self.web._finish_gravity_home(NS(returncode=code, poll=lambda: code), '实测', [0.] * 6)
        self.assertEqual(self.web.home_save['state'], 'saved' if expected else 'failed')
        self.assertEqual(self.web.homes.validate.called, expected)

    def test_real_worker_completion_is_required_by_web(self):
        log = self.drive.run()
        self.assertGreaterEqual(self.drive.time, 3.30)
        self.assertLess(self.drive.time, 3.35)
        self.assertTrue(self.drive.arm.normal_return_complete)
        self.assertTrue(self.drive.arm.is_stopped)
        self.assertIn('[zero] complete', log)
        self.save(log, True)
        for invalid in ('Zero sent and hold complete', '[zero] verified ok', '[zero] complete ok',
                        '[zero] complete sent\n[zero] verified ok', log + '[zero] fault disable failed\n',
                        log + '[thermal] return J5 125.0\n'):
            self.save(invalid)
        self.save(log, code=1)
        self.web.gravity_calibration = 'different'
        self.save(log)

    def test_large_error_keeps_support_then_recovers(self):
        def lag(j, sample):
            if j == 5 and self.drive.time < 7.:
                sample.state.pos = math.radians(5.)
        self.drive.change = lag
        log = self.drive.run()
        self.assertIn('[zero] protecting', log)
        self.assertGreaterEqual(self.drive.time, 7.3)
        self.save(log, True)

    def test_small_residual_is_not_saved(self):
        def residual(j, sample):
            if j == 5:
                sample.state.pos = math.radians(1.3)
        self.drive.change = residual
        log = self.drive.run()
        self.assertIn('[zero] residual', log)
        self.assertFalse(self.drive.arm.normal_return_complete)
        self.save(log)

    def test_blocked_gripper_releases_closing_pressure_without_premature_arm_stop(self):
        def blocked(j, sample):
            if j == 7:
                sample.state.pos = math.radians(18.)
            if j == 2 and self.drive.time < 6.65:
                sample.state.pos = math.radians(4.)
        self.drive.change = blocked
        log = self.drive.run()
        self.assertIn('夹爪未稳定', log)
        self.assertGreater(self.drive.time, 6.9)
        self.assertAlmostEqual(self.drive.commands[-1][1][6], 18.)
        self.save(log)
        events = ReturnEvents()
        events.read(self.web.log_path, False)
        self.assertEqual(events.zero['phase'], 'fault')

    def test_failed_direct_read_keeps_gripper_at_conservative_speed(self):
        self.drive = FakeReturn(position=[0.] * 6 + [120.])
        self.drive.arm._read_positions_rad = Mock(side_effect=RuntimeError('read failed'))
        log = self.drive.run()
        self.assertIn('保守限速', log)
        self.assertGreater(self.drive.time, 7.5)
        motion = np.array([(t, q[-1]) for t, q in self.drive.commands])
        self.assertLessEqual(np.max(abs(np.diff(motion[:, 1]) / np.diff(motion[:, 0]))), 30.00001)
        self.save(log, True)

    def test_temperature_retry_detects_new_overheat_on_another_drive(self):
        def stale(j, sample):
            if j == 1:
                sample.feedback_age_s = .2
        self.drive.change = stale
        self.drive.arm._read_temperatures_once = Mock(return_value=[35.] * 6 + [141.])
        log = self.drive.run()
        self.assertIn('[thermal] disconnect J7', log)
        self.assertEqual(self.drive.commands, [])
        self.save(log)

    def test_seven_axis_interleaved_replies_can_settle(self):
        def lag(j, sample):
            if self.drive.time < 3.:
                return
            seq = sample.feedback_sequence
            sample.feedback_sequence = seq - ((seq + int(j == 7)) % 2)
        self.drive.change = lag
        self.save(self.drive.run(), True)
        self.assertLess(self.drive.time, 3.4)

    def test_disable_failure_after_good_feedback_blocks_save(self):
        self.drive.bridge.disable_all.side_effect = RuntimeError('fake disable failure')
        log = self.drive.run()
        self.assertTrue(self.drive.arm.zero_verified)
        self.assertFalse(self.drive.arm.disable_succeeded)
        self.assertIn('[zero] fault', log)
        self.save(log)

    def test_feedback_stalls_and_drive_faults_are_terminal(self):
        for field, value in [('feedback_sequence', 0), ('feedback_age_s', .2)]:
            self.drive = FakeReturn()
            def interrupt(j, sample):
                if j == 4:
                    setattr(sample, field, value)
            self.drive.change = interrupt
            log = self.drive.run()
            self.assertIn('100 ms', log)
            self.assertLess(self.drive.time, .12)
            self.save(log)
        self.drive = FakeReturn()
        self.drive.register_fault = lambda j: 1 if self.drive.time >= 3. and j == 5 else 0
        log = self.drive.run()
        self.assertIn('J5 驱动故障', log)
        self.save(log)

    def test_abort_during_protection_has_priority(self):
        def abort(j, sample):
            if j == 3:
                sample.state.pos = math.radians(5.)
            if self.drive.time >= 6.2:
                self.drive.arm.abort_return_event.set()
        self.drive.change = abort
        log = self.drive.run()
        self.assertIn('[zero] protecting', log)
        self.assertIn('[zero] abort', log)
        self.assertLess(self.drive.time, 6.22)
        self.save(log)

    def test_gripper_overheat_is_checked_in_motion_and_during_hold(self):
        for at in (.7, 3.1):
            self.drive = FakeReturn()
            def hot(j, sample):
                if j == 7 and self.drive.time >= at:
                    sample.state.t_mos = 141.
            self.drive.change = hot
            log = self.drive.run()
            self.assertIn('[thermal] disconnect J7', log)
            self.assertLess(self.drive.time, at + .012)
            self.save(log)

    def test_thermal_trip_slows_remaining_gripper_motion(self):
        self.drive = FakeReturn(position=[0.] * 6 + [120.])
        def hot(j, sample):
            if j == 2 and self.drive.time >= .5:
                sample.state.t_mos = 126.
        self.drive.change = hot
        log = self.drive.run()
        self.assertIn('[thermal] return J2', log)
        self.assertTrue(self.drive.arm.zero_verified)
        motion = np.array([(t, q[-1]) for t, q in self.drive.commands if t > .5])
        self.assertLessEqual(np.max(abs(np.diff(motion[:, 1]) / np.diff(motion[:, 0]))), 30.00001)
        self.save(log)

    def test_thermal_timeout_never_waits_for_large_residual(self):
        def lag(j, sample):
            if j == 5:
                sample.state.pos = math.radians(4.)
        self.drive.change = lag
        log = self.drive.run(thermal=True)
        self.assertIn('高温回零未及时确认', log)
        self.assertNotIn('[zero] protecting', log)
        self.assertLess(self.drive.time, 6.02)
        self.save(log)

    def test_dashboard_ignores_partial_lines_and_resets_between_sessions(self):
        path = self.web.log_path
        events = ReturnEvents()
        path.write_bytes(b'[thermal] warning J7 115.0\n[zero] verified ok\n[zero] comp')
        self.assertEqual(events.read(path, True)['joint'], 'J7')
        self.assertFalse(events.normal_return_complete)
        with path.open('ab') as out:
            out.write(b'lete disabled\n[thermal] clear J7 90.0\n')
        self.assertIsNone(events.read(path, True))
        self.assertTrue(events.normal_return_complete)
        events.read(path.with_name('fresh.log'), True)
        self.assertIsNone(events.zero)
        self.assertFalse(events.normal_return_complete)


if __name__ == '__main__':
    unittest.main()
