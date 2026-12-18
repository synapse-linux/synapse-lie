# SPDX-License-Identifier: MIT
"""Counterexamples for the Q2 C1 continuation proof."""
from copy import deepcopy
import unittest

from c1_q2_boundary import FRONTIERS, PROBES, compare, compare_probes, submissions


def trace(arm):
    count = 128 if arm == "ar" else 135
    lines = []
    for n in FRONTIERS:
        panels = 36 if n <= 8192 or arm in ("ar", "panel", "both") else 0
        route = "0 46 46" if n <= 8192 or arm in ("ar", "hc", "both") else "46 0 0"
        lines.append(f"G01_CHUNK {n} 0 {panels} {route}")
        if n >= 8192:
            lines.extend(f"G01_PART {i} 3 {i} 4 1 4 16 {'1'*64}" for i in range(count))
            lines.append(f"G01_HC {route} {count} 248320 {'2'*64}")
    return lines


class Boundary(unittest.TestCase):
    def test_require_paired_gain_beyond_spread_and_in_both_orders(self):
        positive = [100, 103, 103, 100, 104, 100, 100, 103]
        proof = compare(positive, "pp")
        self.assertTrue(proof["passed"])
        self.assertEqual(proof["both"], [103, 103, 104, 103])
        for bad in ([100, 101, 101, 100, 102, 101, 102, 103],
                    [100, 109, 99, 100, 101, 100, 100, 109],
                    [100, 100, 109, 100, 100, 100, 100, 109]):
            self.assertFalse(compare(bad, "pp")["passed"])
        for bad in (positive[1:], positive[:7]+[float("nan")], positive[:7]+[0]):
            with self.assertRaises(ValueError):
                compare(bad, "pp")

    def test_tg_can_fail_independently(self):
        self.assertTrue(compare([30]*8, "tg")["passed"])
        self.assertFalse(compare([30]*7+[29], "tg")["passed"])
        self.assertFalse(compare([30, 29.5, 29.5, 30, 29.5, 30, 30, 30], "tg")["passed"])

    def test_probes_separate_state_logits_and_dispatch(self):
        probes = {arm: submissions(trace(arm), arm) for arm in PROBES}
        for witness in compare_probes(probes):
            self.assertTrue(all(witness["expected_calls"].values()))
            self.assertTrue(all(witness["same_logits"].values()))
            self.assertTrue(all(witness["same_mtp_state"].values()))
        for key in ("state_sha256", "logits"):
            broken = deepcopy(probes)
            broken["both"]["state"][1][key] = "3"*64
            witness = compare_probes(broken)[1]
            self.assertEqual(witness["same_mtp_state"]["both"], key != "state_sha256")
            self.assertEqual(witness["same_logits"]["both"], key != "logits")
        probes["panel"]["calls"][5] = [36, 0, 46, 46]
        self.assertFalse(compare_probes(probes)[2]["expected_calls"]["panel"])

    def test_malformed_trace_is_not_a_valid_negative_result(self):
        lines = trace("both")
        for bad in (lines[1:], lines+["G01_STATE unavailable"], lines[:-2]+lines[-1:],
                    [lines[0].replace("0 46 46", "0 46 45")]+lines[1:],
                    [lines[1], lines[0]] + lines[2:]):
            with self.assertRaises(ValueError):
                submissions(bad, "both")
