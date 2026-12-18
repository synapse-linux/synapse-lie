# SPDX-License-Identifier: MIT
import unittest

from row_pages.reads import observations
from row_pages.summary import characterize
from test_c1_row_clock import line, prompt


class PageTest(unittest.TestCase):
    def setUp(self):
        self.lines = prompt() + [
            line("G01_VIEW", 20, 30, 0, 102400491520),
            line("G01_VIEW_TIME", 2, 90001, 90004),
            line("G01_TICKET", 2, 16, 1, 0, 90000, 8000000, 8000002, 8000003, 8000005, 8000008),
            line("G01_BATCH", 2, 1, 0, 1, 90005, 90006, 7999900, 7999901, 1, 320,
                 7000000, 7000000, 90010),
            line("G01_READ", 2, 0, 3840, 2, 1, 3, 90007, 90010, 7000000, 7090020, 300, 8, 1, 0)]
        self.calls = [dict(generation=2, calls=1, largest_pread_ns=7000000, position=2048,
                           reserved=1, reader_ns=7200000, service_ns=44000000)]
        self.review = dict(page_reads=1, incomplete_at_read=1)
        self.asset = dict(stat=dict(device=20, inode=30, bytes=102400491520))

    def test_only_one_of_two_pages_was_present(self):
        data = characterize(self.lines, self.calls, self.review, self.asset)
        self.assertEqual(data["all"]["classes"], {"missing_to_missing": 1})
        self.assertEqual(data["all"]["missing_after"], 0)
        self.assertEqual(data["slow"]["positive_input"], 1)
        self.assertEqual(data["delays"][0]["slow"][0]["row"], 12)
        self.assertEqual(data["median_worker_sample_ns"], 13)

    def test_cached_followup_and_loss_of_residency(self):
        self.lines[-1] = line("G01_READ", 2, 0, 3840, 3, 0, 1, 90007, 90010, 7000000,
                              7090020, 300, 0, 1, 0)
        self.lines += [line("G01_VIEW_TIME", 3, 8000020, 8000021),
                       line("G01_TICKET", 3, 16, 0, 0, 8000010, 8000022, 8000023, 8000024,
                            8000026, 8000028)]
        self.calls.append(dict(generation=3, calls=0, largest_pread_ns=0, reader_ns=0))
        data = characterize(self.lines, self.calls, self.review, self.asset)
        self.assertEqual(data["slow"]["classes"], {"resident_to_missing": 1})
        self.assertEqual(data["slow"]["missing_after"], 1)
        self.assertEqual(data["all"]["positive_input"], 0)

    def test_reject_other_file_or_wrong_reference(self):
        with self.assertRaisesRegex(ValueError, "unexpected file"):
            characterize(self.lines, self.calls, self.review,
                         dict(stat=dict(self.asset["stat"], inode=31)))
        with self.assertRaisesRegex(ValueError, "review count"):
            characterize(self.lines, self.calls, dict(self.review, incomplete_at_read=0), self.asset)
        with self.assertRaisesRegex(ValueError, "executor join"):
            characterize(self.lines, [dict(self.calls[0], generation=3)], self.review, self.asset)

    def test_reject_unmatched_observations(self):
        for alt in (self.lines[:-1], self.lines + self.lines[-1:],
                    self.lines[:-4]+[line("G01_VIEW_TIME", 2, 90001, 90006)]+self.lines[-3:]):
            with self.assertRaises(ValueError):
                observations(alt)
