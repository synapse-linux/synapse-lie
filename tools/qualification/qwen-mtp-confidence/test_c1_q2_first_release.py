# SPDX-License-Identifier: MIT
"""Separate the first MTP prefill from both decode and a restored chunk."""
from copy import deepcopy
from unittest import TestCase

from c1_q2_first_release import ORDER, PROBES, score, states


def fixture():
    x = {}
    for mode in PROBES:
        calls = [[36, 0, 46, 46] for _ in range(2)]
        if mode == "control":
            calls[0] = [36, 46, 0, 0]
        sections = 128 if mode == "ar" else 135
        state = [dict(logits=i, sections=sections, state_sha256=(sections, i)) for i in range(2)]
        x[mode] = dict(calls=calls, state=state)
    return x


def walks():
    return [[dict(pp=1010 if arm == "first" else 1000, tg=33), dict(pp=950, tg=35)] for arm in ORDER]


class FirstBlock(TestCase):
    def test_require_control_and_candidate_identity(self):
        cases = fixture()
        self.assertTrue(all(states(cases, cases).values()))
        for mode in PROBES:
            for i in range(2):
                bad = deepcopy(cases)
                bad[mode]["calls"][i][0] -= 1
                self.assertFalse(states(bad, cases)["routes"])
                bad = deepcopy(cases)
                bad[mode]["state"][i]["logits"] = None
                self.assertFalse(states(bad, cases)["logits"])

    def test_full_mtp_state_both_starts(self):
        for i in range(2):
            cases = fixture()
            cases["first"]["state"][i]["state_sha256"] = None
            self.assertFalse(states(cases, cases)["mtp_state"])
        cases["control"]["state"].pop()
        with self.assertRaises(ValueError):
            states(cases, cases)

    def test_ignore_ar_anchors_and_reject_large_second_block_shift(self):
        samples = walks()
        samples[0][0]["pp"] = 300
        samples[-1][0]["pp"] = 2500
        rows, checks = score(samples)
        self.assertTrue(all(checks.values()))
        self.assertAlmostEqual(rows[0]["pp"]["median_delta_pct"], 1.)
        self.assertNotIn("passed", rows[1]["pp"])
        for arm, walk in zip(ORDER, samples, strict=True):
            if arm == "first":
                walk[1]["pp"] *= 1.02
        self.assertFalse(score(samples)[1]["pp"])

    def test_decode_regression_on_either_step_is_independent(self):
        for i in range(2):
            samples = walks()
            samples[2][i]["tg"] *= 0.96
            self.assertEqual(score(samples)[1], {"pp": True, "tg": False})
