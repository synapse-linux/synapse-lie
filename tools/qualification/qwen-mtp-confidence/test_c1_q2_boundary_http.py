# SPDX-License-Identifier: MIT
"""Counterexamples for the integrated Q2 HTTP checks."""
from unittest import TestCase

from c1_q2_boundary_http import ORDER, summarize
from c1_task_replay import TASKS


def fixtures():
    return {arm: {k: dict(ok=True, status=200, answer=k, completion=8,
                          drafted=12 if arm.startswith("mtp") else 0,
                          accepted=6 if arm.startswith("mtp") else 0,
                          calls=2 if arm.startswith("mtp") else 8)
                  for k in TASKS} for arm in ORDER}


class HttpBoundaryTest(TestCase):
    def test_require_complete_comparison(self):
        cases = fixtures()
        self.assertTrue(summarize(cases)["qualified"])
        del cases["mtp-panel"]
        with self.assertRaises(ValueError):
            summarize(cases)
        cases = fixtures()
        del cases["ar-auto"]["typed_tool"]
        with self.assertRaises(ValueError):
            summarize(cases)

    def test_separate_count_and_answer_regressions(self):
        cases = fixtures()
        cases["mtp-hc"]["structured_math"]["drafted"] += 1
        check = summarize(cases)
        self.assertEqual(check["passed"], 15)
        self.assertTrue(check["visible_parity"])
        self.assertFalse(check["mtp_count_parity"])
        self.assertFalse(check["qualified"])
        cases = fixtures()
        cases["mtp-both"]["typed_tool"]["answer"] = "changed"
        check = summarize(cases)
        self.assertTrue(check["mtp_count_parity"])
        self.assertFalse(check["visible_parity"])
        self.assertFalse(check["qualified"])

    def test_negative_answers_are_evidence(self):
        cases = fixtures()
        cases["mtp-panel"]["exact_recall"] = dict(ok=False, status=429)
        check = summarize(cases)
        self.assertFalse(check["qualified"])
        self.assertEqual(check["passed"], 14)
        self.assertEqual(check["comparisons"]["mtp-panel"]["regressions"], ["exact_recall"])
        cases = fixtures()
        for row in cases.values():
            row["typed_tool"]["ok"] = False
        check = summarize(cases)
        self.assertTrue(check["visible_parity"])
        self.assertEqual(check["passed"], 10)
        self.assertFalse(check["qualified"])
