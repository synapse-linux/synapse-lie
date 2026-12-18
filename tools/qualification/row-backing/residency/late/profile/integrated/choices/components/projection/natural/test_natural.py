# SPDX-License-Identifier: MIT
"""No inference. Guard the stopping, phase and scoring contracts."""
import json
from pathlib import Path
import unittest

from natural_result import assess
from natural_review import work, check_trace
from requests_14k import fixture


def traces(wide):
    rows = []
    for i in range(7):
        early = i < 4
        row = [2048*(i+1), 1, 2048*i, 2048, 262273, int(wide), int(early or wide),
               36*early, 47*early, 96*(early or wide), 0, 0, 0]
        rows.append("G01_PREFILL "+json.dumps(row))
    return rows


class Natural(unittest.TestCase):
    def test_isolated_arms(self):
        for job in work(Path("/run/job"), "/model")[1:]:
            self.assertNotIn("--ignore-eos", job["argv"])
            self.assertNotIn("--mtp", job["argv"])
            self.assertNotIn("G01_TRAJECTORY", job["env"])
            if job["name"].endswith("-base"):
                self.assertEqual(job["env"], {})
            else:
                self.assertEqual(job["env"]["LIE_DIAG_QWEN_LATE_GDN_PANEL16"], "0")
                self.assertEqual(job["env"]["LIE_DIAG_QWEN_Q4_LATE_RESIDUAL"], "0")

    def test_trace_drift(self):
        for key in ("base", "wide"):
            events = traces(key == "wide")
            self.assertEqual(len(check_trace(events, key)), 7)
            for changed in (events[:-1], events+["G01_MATCH []"], events+["G01_OUTSIDE_PREFILL"],
                            events[:6]+traces(key != "wide")[6:], events[::-1]):
                with self.assertRaises(ValueError):
                    check_trace(changed, key)

    def test_updated_answer_and_stop(self):
        vocab = ["VIOLET-42", "GREEN-18", "Ċ", "<|im_end|>"]
        self.assertTrue(assess("exact_recall", [0, 2], "stop", vocab)["passed"])
        self.assertFalse(assess("exact_recall", [0], "length", vocab)["passed"])
        for bad in ([1], [1, 0], [0, 3], []):
            self.assertFalse(assess("exact_recall", bad, "stop", vocab)["passed"])
        text = fixture("exact_recall")["messages"][0]["content"]
        self.assertLess(text.index(vocab[1]), text.index(vocab[0]))

    def test_integer_contract(self):
        vocab = ['{"remaining":Ġ362}', '{"remaining":362.0}', '{"remaining":1,"remaining":362}']
        for k in range(len(vocab)):
            self.assertEqual(assess("structured_math", [k], "stop", vocab)["passed"], k == 0)
