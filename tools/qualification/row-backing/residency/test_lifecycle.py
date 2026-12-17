# SPDX-License-Identifier: MIT
import unittest

from lifecycle import GROW, boundary, cover, read_bounds


class Lifecycle(unittest.TestCase):
    def setUp(self):
        self.job = dict(total_ns=120, queue_timing_valid=True, queue_ns=2,
                        checkpoint_restore_ns=6, checkpoint_prefill_ns=20,
                        checkpoint_capture_ns=7, checkpoint_decode_ns=60, first_token_ns=54)

    def test_accounting(self):
        got = boundary(self.job, 122, 10)
        self.assertEqual((got["outside"], got["before_upper"], got["after_lower"]), (25, 9, 16))
        late = boundary(dict(self.job, first_token_ns=119), 120, 10)
        self.assertEqual((late["before_upper"], late["after_lower"]), (25, 0))

    def test_overlapping_intervals(self):
        for change in (dict(total_ns=94), dict(first_token_ns=44), dict(queue_timing_valid=False),
                       dict(checkpoint_capture_ns=-1), dict(first_token_ns=121)):
            with self.assertRaises(ValueError):
                boundary(dict(self.job, **change), 122, 10)
        with self.assertRaises(ValueError):
            boundary(self.job, 119, 10)

    def test_poll_order_and_next_poll(self):
        polls = [[0, 0, 10, 0, 0, 0, 1, 2], [1, 14, 17, 0, 0, 0, 4, 5],
                 [2, 14, 20, 0, 0, 0, 7, 8]]
        self.assertEqual(read_bounds(polls, 14), [10, 20])
        for bad in (polls[:2], polls[::-1], polls[:2]+[[2, 12, 21, 0, 0, 0, 7, 8]]):
            with self.assertRaises(ValueError):
                read_bounds(bad, 14)

    def test_extension_is_not_an_additional_charge(self):
        match = GROW.fullmatch("G01_GROW previous=12288 end=14336 segments=2 added=400 start=100 stop=111")
        event = dict(phase="prefill", ns=11, added=400, previous=12288, end=14336)
        prompt = [0]*4+[95, 106, 119, 115]
        self.assertEqual(cover(event, match, prompt, [0,0,120,125], {}), 6)
        for phase in ("decode", "restore"):
            with self.assertRaises(ValueError):
                cover(dict(event, phase=phase), match, prompt, [0,0,120,125], dict(restore=22))
