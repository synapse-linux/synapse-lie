# SPDX-License-Identifier: MIT
"""Counterexamples for the prefill witness and timing comparison."""
import unittest

from c1_ar_native import measure
from c1_hc_start import capture, paired, verify_frontiers
from test_c1_ar_native import series


def marks(control):
    rows = [f"G01_PART {i} 3 0 4 1 4 16 {'a'*64}" for i in range(135)]
    route = "46 0 0" if control else "0 46 46"
    return rows + [f"G01_HC {route} 135 248320 {'b'*64}"]


class ResidualReplay(unittest.TestCase):
    def test_require_producer_and_resume(self):
        rows = marks(False)
        self.assertEqual(capture(rows, "B")["calls"], [0, 46, 46])
        for bad in (marks(True), rows[1:], rows + rows[-1:],
                    rows[:-1] + [rows[-1].replace("0 46 46", "0 45 46")]):
            with self.assertRaises(ValueError):
                capture(bad, "B")

    def test_state_and_logits_checked_separately(self):
        pair = {"mtp-base": capture(marks(True), "A"), "mtp-trial": capture(marks(False), "B")}
        verify_frontiers(pair)
        for i in (0, -1):
            rows = marks(False)
            rows[i] = rows[i][:-1] + "c"
            pair["mtp-trial"] = capture(rows, "B")
            with self.assertRaises(ValueError):
                verify_frontiers(pair)

    def test_capture_is_never_a_timing(self):
        events = series()
        events = events[:4] + events[-1:]
        events[0].update(warmups=0, repetitions=1)
        events[2]["warmup"] = False
        args = (events, "ar", list(range(2048)), list(range(128)), [0, 0, 128])
        self.assertIsNone(measure(*args, capture=True))
        with self.assertRaises(ValueError):
            measure(*args)
        events[2]["output_ids"][-1] += 1
        with self.assertRaises(ValueError):
            measure(*args, capture=True)

    def test_keep_both_orders(self):
        runs = {f"timing-q2-{mode}-{suffix}": dict(pp=100, tg=20)
                for mode in ("ar-base", "mtp-base", "mtp-trial") for suffix in "ab"}
        runs["timing-q2-mtp-trial-a"]["pp"] = 125
        runs["timing-q2-mtp-trial-b"]["pp"] = 75
        self.assertEqual(paired(runs)["pp"]["paired_pct"], [25, -25])
