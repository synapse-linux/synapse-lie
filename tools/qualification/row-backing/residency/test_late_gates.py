# SPDX-License-Identifier: MIT
"""Counterexamples for the late Q4 full-timer and dispatch checks."""
import unittest
from late_gates import ORDER, compare, dispatch, times, validate_runs


def sample(pp=120, wait=10, tg=55):
    return dict(pp_ns=pp, tg_ns=tg, request_ns=pp+tg+5, pp_wait_ns=wait,
                survey_ns=5, pp_other_ns=pp-wait-5, tg_wait_ns=3, tg_other_ns=tg-3,
                worker_bytes=1024, missing=1)


def capture(name):
    kind = name.split("-")[0]
    calls = [36 if kind in ("panel", "both") else 0, 47 if kind in ("hc", "both") else 0]
    points = [dict(depth=i*2048, growth_ns=2 if i >= 6 else 0,
                   mapped=32768 if i >= 6 else 16384, payload=55*i) for i in range(1, 11)]
    return dict(dispatch=dispatch([[36, 47]]*4 + [calls]*6), points=points)


class LateGate(unittest.TestCase):
    def test_require_raw_and_remaining_improvement(self):
        control = times([sample()]*6)
        self.assertTrue(compare(control, times([sample(119)]*6))["passed"])
        for row in (sample(), sample(119, 8), sample(130, 40), sample(100, 8, 56)):
            self.assertFalse(compare(control, times([row]*6))["passed"])
        with self.assertRaises(ValueError):
            times([sample()]*5)
        with self.assertRaises(ValueError):
            times([dict(sample(), pp_other_ns=120)]*6)

    def test_witness_and_mapping_failures(self):
        runs = {name:capture(name) for name in ORDER}
        validate_runs(runs)
        for key in ("mapped", "growth_ns", "payload", "depth"):
            runs["panel-b"] = capture("panel-b")
            runs["panel-b"]["points"][7][key] = 0
            with self.assertRaises(ValueError):
                validate_runs(runs)
        for period, counts in [("early", [0, 0]), ("late", [0, 0]),
                               ("late", [36, 47]), ("late", [35, 0])]:
            runs["panel-b"] = capture("panel-b")
            runs["panel-b"]["dispatch"][period][0] = counts
            with self.assertRaises(ValueError):
                validate_runs(runs)
