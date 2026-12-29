"""GPU worker scheduling must not leak to control or cleanup."""
import unittest
from unittest.mock import patch, call

from robot_follow.perception.scheduling import vision_cores


class SchedulingTests(unittest.TestCase):
    @patch('os.sched_setaffinity', create=True)
    @patch('os.sched_getaffinity', return_value={1, 2, 4, 6}, create=True)
    @patch('pathlib.Path.read_text', return_value='0-2,6\n')
    def test_restore_on_failure_and_respect_allowed_cores(self, read, get, set_mask):
        with self.assertRaises(RuntimeError), vision_cores(True):
            set_mask.assert_called_once_with(0, {1, 2, 6})
            raise RuntimeError('inference failed')
        self.assertEqual(set_mask.call_args_list, [call(0, {1, 2, 6}), call(0, {1, 2, 4, 6})])

    @patch('os.sched_setaffinity', create=True)
    @patch('os.sched_getaffinity', return_value={1, 2, 3}, create=True)
    @patch('pathlib.Path.read_text', side_effect=[OSError(), 'invalid', '0-1', '0-3'])
    def test_no_change_when_unavailable_or_too_few_cores(self, read, get, set_mask):
        for enabled in (False, True, True, True, True):
            with vision_cores(enabled):
                pass
        set_mask.assert_not_called()
