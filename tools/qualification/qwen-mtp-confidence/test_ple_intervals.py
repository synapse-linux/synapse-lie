# SPDX-License-Identifier: MIT
"""Host fixtures for overlapping reads and GPU marker accounting."""
import unittest

from ple_intervals import kernel_stats, measure, union_ns


class ReadIntervals(unittest.TestCase):
    def setUp(self):
        self.row = [0, 1, 32768, 5242880, 10, 70, 20, 40, 45, 80, 90, 101]
        self.chunk = dict(offset_ns=9, ns=85, user=0)

    def decode(self):
        return measure(self.row, 0, self.chunk, 10)

    def test_only_wait_after_consumer_entry(self):
        data = self.decode()
        self.assertEqual((data['reader_ns'], data['wait_ns'], data['pending_ns']), (60, 35, 25))
        self.assertEqual((data['nonwait_ns'], data['stage_other_ns']), (50, 15))

    def test_ready_on_entry(self):
        self.row[5] = 30
        self.assertEqual(self.decode()['pending_ns'], 0)
        self.row[8:10] = [0, 0]
        self.assertEqual((self.decode()['wait_ns'], self.decode()['stage_other_ns']), (0, 50))

    def test_reject_late_or_missing_wait(self):
        self.row[8:10] = [0, 0]
        with self.assertRaisesRegex(ValueError, 'missing wait'):
            self.decode()
        self.row[8:10] = [45, 65]
        with self.assertRaisesRegex(ValueError, 'impossible read'):
            self.decode()

    def test_wrong_owner_and_shape(self):
        for i in [0, 1, 2, 3]:
            self.row[i] += 1
            with self.assertRaisesRegex(ValueError, 'shape'):
                self.decode()
            self.row[i] -= 1

    def test_union_clips_parallel_dispatches(self):
        self.assertEqual(union_ns([(6, 12), (1, 5), (2, 4), (7, 9)], 3, 10), 6)
        self.assertEqual(union_ns([(1, 5)], 7, 6), 0)

    def test_marker_epoch_and_uncertainty(self):
        data = kernel_stats((1000, 1083), [(1024, 1030, "x"), (1059, 1070, "y")], self.decode())
        self.assertEqual(data['kernel_union_ns'], 17)
        self.assertEqual(data['wait_kernel_min_ns'], 4)
        self.assertEqual(data['wait_kernel_max_ns'], 8)
        with self.assertRaisesRegex(ValueError, 'marker clocks'):
            kernel_stats((1000, 1080), [(1024, 1030, "x")], self.decode())
        with self.assertRaisesRegex(ValueError, 'outside marker'):
            kernel_stats((1000, 1083), [(1059, 1090, "y")], self.decode())
