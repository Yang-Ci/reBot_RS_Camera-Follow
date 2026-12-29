import hashlib
import json
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'web'))
from home_manager import HomeManager
from robot_process import RobotProcess
from hand_fixtures import add_calibration
from robot_follow.runtime.home_profiles import save_profile


class HomeManagerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.manager = HomeManager(self.root)
        self.calibration = add_calibration(self.root)
        self.path = save_profile(self.manager.directory, '用户甲', [0] * 6, [.1, .2, .3], self.calibration)

    def test_start_requires_a_home_even_if_one_named_profile_exists(self):
        (self.root / 'config/home_pose.json').unlink()
        robot = RobotProcess(self.root)
        with mock.patch.object(robot, 'cameras') as scan, mock.patch('robot_process.subprocess.Popen') as spawn:
            for profile in (None, ''):
                with self.assertRaisesRegex(ValueError, '设置 HOME'):
                    robot.start(camera='gemini305', home_profile=profile)
            scan.assert_not_called()
            spawn.assert_not_called()

    def test_list_and_check_revalidate_before_use(self):
        item = self.manager.list()[0]
        self.assertEqual(item['name'], '用户甲')
        with mock.patch.object(self.manager, 'validate', return_value={'valid': True}) as validator:
            self.assertEqual(self.manager.checked_path(item['id']), self.path)
            validator.assert_called_once_with('用户甲', [0.] * 6, save=False)

    def test_tampered_or_external_paths_rejected(self):
        for profile_id in ('../other', 'a'*63, '', None):
            with self.subTest(profile_id=profile_id), self.assertRaises(ValueError):
                self.manager.read(profile_id)
        data = json.loads(self.path.read_text())
        data['name'] = '其他用户'
        self.path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            self.manager.read(self.path.stem)
        self.assertEqual(self.manager.list(), [])

    def test_failed_validation_is_reported(self):
        result = subprocess.CompletedProcess([], 1, '', 'HOME_ERROR=HOME 超出工作空间\n')
        with mock.patch('home_manager.subprocess.run', return_value=result):
            with self.assertRaisesRegex(ValueError, '超出工作空间'):
                self.manager.validate('用户甲', [0]*6, save=True)

    def test_save_is_blocked_while_controller_running(self):
        robot = RobotProcess(self.root)
        with mock.patch.object(robot, '_running', return_value=True), \
                mock.patch.object(robot.homes, 'validate') as validate:
            with self.assertRaisesRegex(RuntimeError, '退出'):
                robot.save_home('用户甲', [0]*6)
            validate.assert_not_called()

    def test_gravity_save_refuses_stale_or_unstable_feedback(self):
        robot = RobotProcess(self.root)
        robot.process_mode = 'gravity'
        row = {'phase': 'gravity', 'home_ready': '1', 'fb_valid': '1', 'fb_age_ms': '10',
               **{f'q_act_{i}': '0' for i in range(1, 7)}}
        robot.telemetry = mock.Mock()
        with mock.patch.object(robot, '_ready', return_value=True), \
                mock.patch.object(robot.homes, 'validate') as validate:
            for sample in ((row, .4), ({**row, 'home_ready': '0'}, .01)):
                robot.telemetry.latest.return_value = sample
                with self.assertRaisesRegex(RuntimeError, '新鲜的实际反馈'):
                    robot.save_gravity_home('测试')
            validate.assert_not_called()

    def test_existing_profiles_remain_visible_but_cannot_start_after_rezero(self):
        self.calibration['joint_offset_rad'][0] += .01
        (self.root / 'config/joint_offset.local.json').write_text(json.dumps(self.calibration))
        self.assertIn('未绑定', self.manager.list()[0]['error'])
        with mock.patch('home_manager.subprocess.run') as run:
            with self.assertRaisesRegex(ValueError, '未绑定'):
                self.manager.checked_path(self.path.stem)
            with self.assertRaisesRegex(ValueError, '未绑定'):
                self.manager.check_default()
            run.assert_not_called()

    def test_manual_home_save_rejects_stale_browser_calibration(self):
        robot = RobotProcess(self.root)
        with mock.patch.object(robot.homes, 'validate') as validate:
            with self.assertRaisesRegex(ValueError, '刷新'):
                robot.save_home('桌面', [0.]*6, 'previous')
            validate.assert_not_called()
            token = robot.homes.calibration_id()
            robot.save_home('桌面', [0.]*6, token)
            validate.assert_called_once_with('桌面', [0.]*6, save=True, calibration_id=token)

    def test_setting_first_absolute_home_needs_only_name_and_six_angles(self):
        (self.root / 'config/joint_offset.json').write_text(json.dumps({'joint_offset_rad': [.03]*6}))
        (self.root / 'config/home_pose.json').unlink()
        robot = RobotProcess(self.root)
        angles = [15., 24., 30., -9., 2., 6.]
        with mock.patch.object(robot.homes, 'validate') as validate:
            robot.save_home('起点', angles)
            validate.assert_called_once_with('起点', angles, save=True, calibration_id=robot.homes.calibration_id())

    def test_postvalidation_requires_new_locked_frame_and_same_pose(self):
        robot = RobotProcess(self.root)
        robot.process_mode = 'gravity'
        robot.process = mock.Mock()
        robot.gravity_calibration = robot.homes.calibration_id()
        robot.telemetry = mock.Mock()
        initial = {'phase': 'gravity', 'home_ready': '1', 'gravity_state': 'LOCKED',
                   'fb_age_ms': '0', 'fb_valid': '1', 'host_time': str(time.monotonic()),
                   **{f'q_act_{i}': '0' for i in range(1, 7)}}
        def fresh(**kw):
            return ({**initial, 'host_time': str(time.monotonic()), **kw}, 0.)
        with mock.patch.object(robot, '_ready', return_value=True), \
                mock.patch.object(robot.homes, 'validate'), \
                mock.patch.object(robot, '_return_and_save') as save:
            for change in ({'gravity_state': 'FOLLOW'}, {'q_act_4': '.01'},
                           {'servo_failed': '1'}, {'fb_age_ms': '-1'}):
                samples = iter([(initial, .01), (initial, .02), None])
                robot.telemetry.latest.side_effect = lambda: next(samples, fresh(**change))
                with self.subTest(change=change), self.assertRaises(RuntimeError):
                    robot.save_gravity_home('测试')
                save.assert_not_called()
                robot.process.send_signal.assert_not_called()

    def test_queued_feedback_alone_cannot_authorize_shutdown_or_save(self):
        robot = RobotProcess(self.root)
        robot.process_mode = 'gravity'
        robot.process = mock.Mock()
        robot.gravity_calibration = robot.homes.calibration_id()
        robot.telemetry = mock.Mock()
        row = {'phase': 'gravity', 'home_ready': '1', 'gravity_state': 'LOCKED',
               'fb_age_ms': '0', 'fb_valid': '1', 'host_time': str(time.monotonic()),
               **{f'q_act_{i}': '0' for i in range(1, 7)}}
        robot.telemetry.latest.return_value = (row, .01)
        with mock.patch.object(robot, '_ready', return_value=True), \
                mock.patch.object(robot.homes, 'validate'):
            with self.assertRaisesRegex(RuntimeError, '300 ms'):
                robot.save_gravity_home('测试')
        robot.process.send_signal.assert_not_called()

    def test_manual_shutdown_can_interrupt_model_validation_and_blocks_save(self):
        robot = RobotProcess(self.root)
        robot.process_mode = 'gravity'
        robot.process = mock.Mock()
        robot.process.poll.return_value = None
        robot.gravity_calibration = robot.homes.calibration_id()
        def interrupt(*args, **kwargs):
            self.assertFalse(robot.lock.locked())
            with self.assertRaisesRegex(RuntimeError, '重复保存'):
                robot.save_gravity_home('再次保存')
            robot.shutdown()
        with mock.patch.object(robot, '_stable_gravity_pose', return_value=[0.]*6), \
                mock.patch.object(robot.homes, 'validate', side_effect=interrupt):
            with self.assertRaisesRegex(RuntimeError, '已退出或切换'):
                robot.save_gravity_home('测试')
        robot.process.send_signal.assert_called_once()
        self.assertIsNone(robot.home_save)

    def test_gravity_save_does_not_claim_success_when_return_was_aborted(self):
        robot = RobotProcess(self.root)
        robot.log_path = self.root / 'return.log'
        robot.log_path.write_text('[Return-to-zero error / 回零错误] CAN timeout')
        process = mock.Mock(returncode=0)
        process.poll.return_value = 0
        with mock.patch.object(robot.homes, 'validate') as validate:
            robot._finish_gravity_home(process, '测试', [0.]*6)
            self.assertEqual(robot.home_save['state'], 'failed')
            self.assertIn('未确认回零', robot.home_save['error'])
            validate.assert_not_called()

    def test_gravity_save_marks_failed_if_handoff_fails(self):
        robot = RobotProcess(self.root)
        robot.ready_path = self.root / 'ready'
        robot.ready_path.write_text('stop_failed=12345')
        process = mock.Mock(pid=12345)
        process.poll.return_value = None
        process.wait.side_effect = subprocess.TimeoutExpired('fake', .2)
        with mock.patch.object(robot.homes, 'validate') as validate:
            robot._finish_gravity_home(process, '测试', [0.]*6)
            self.assertEqual(robot.home_save['state'], 'failed')
            self.assertIn('交接失败', robot.home_save['error'])
            validate.assert_not_called()

    def test_gravity_is_exclusive_and_shutdown_can_be_retried(self):
        import signal
        robot = RobotProcess(self.root)
        python = self.root / '.venv-arm/bin/python'
        python.parent.mkdir(parents=True)
        python.touch()
        class Process:
            pid = 12345
            returncode = None
            signals = []
            def poll(self): return self.returncode
            def send_signal(self, signum): self.signals.append(signum)
        with mock.patch.object(robot, '_other_controller', return_value=False), \
                mock.patch('robot_process.subprocess.Popen', return_value=Process()) as popen:
            robot.start_gravity()
            self.assertEqual(robot.status()['process_mode'], 'gravity')
            self.assertIn('pass_fds', popen.call_args.kwargs)
            with self.assertRaises(RuntimeError): robot.start()
            with self.assertRaises(RuntimeError): robot.follow(True)
            with self.assertRaises(RuntimeError): robot.save_home('甲', [0]*6)
            robot.shutdown()
            self.assertEqual(robot.process.signals, [signal.SIGINT])
            robot.ready_path.write_text('stop_failed=12345')
            self.assertFalse(robot.status()['stopping'])
            robot.shutdown()
            self.assertEqual(robot.process.signals, [signal.SIGINT, signal.SIGINT])
            robot.process.returncode = 0
            robot.status()

    def test_controller_initiated_stop_overrides_a_lingering_ready_marker(self):
        robot = RobotProcess(self.root)
        robot.process = mock.Mock(pid=827)
        robot.process.poll.return_value = None
        robot.ready_path = self.root / 'ready'
        robot.ready_path.write_text('827')
        robot.log_path = self.root / 'run.log'
        robot.log_path.write_text('[thermal] warning J7 110.0\n')
        self.assertTrue(robot.status()['ready'])
        with robot.log_path.open('a') as stream:
            stream.write('[thermal] return J7 125.0\n')
        with self.assertRaises(RuntimeError):
            robot.follow(True)
        state = robot.status()
        self.assertFalse(state['ready'])
        self.assertTrue(state['stopping'])
        robot.process.send_signal.assert_not_called()

    def test_start_passes_only_validated_profile_path(self):
        robot = RobotProcess(self.root)
        python = self.root / '.venv-arm/bin/python'
        python.parent.mkdir(parents=True)
        python.touch()
        class Process:
            pid = 12345
            returncode = None
            def poll(self): return self.returncode
        with mock.patch.object(robot, '_other_controller', return_value=False), \
                mock.patch.object(robot.homes, 'validate', return_value={'valid': True}) as validator, \
                mock.patch('robot_process.subprocess.Popen', return_value=Process()) as popen:
            robot.start(home_profile=self.path.stem)
            args = popen.call_args.args[0]
            self.assertEqual(args[args.index('--home-file')+1], str(self.path))
            validator.assert_called_once()
            robot.process.returncode = 0
            robot.status()


if __name__ == '__main__':
    unittest.main()
