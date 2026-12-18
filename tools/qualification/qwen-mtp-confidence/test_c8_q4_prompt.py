# SPDX-License-Identifier: MIT
"""Phase decisions and physical C8 controls, without GPU access."""
from pathlib import Path
import unittest

import c8_q4_prompt as c
import c8_q4_repeat as repeat
from c8_q4_prompt_result import compare, phase, summary


class C8Prompt(unittest.TestCase):
    def test_reverse_order(self):
        trial = repeat.reviewer()
        self.assertNotEqual(c.LABEL, trial.LABEL)
        self.assertNotEqual(c.ORDER, trial.ORDER)
        directory = Path("/stage/run")
        key = lambda job: job["name"]
        self.assertEqual(sorted(c.commands(directory, "original"), key=key),
                         sorted(trial.commands(directory, "original"), key=key))
        def result(order):
            return dict(source=c.BUILD, binaries={}, hip=[], inputs=c.INPUT, receipt=dict(order=order),
                        runs={n: dict(outputs=list(range(8)), counts=[128]*8,
                                      job_prefill_ns=list(range(1, 9))) for n in order})
        a, b = result(c.ORDER), result(trial.ORDER)
        self.assertEqual(compare(a, b)["ar_control_stream_matches"], 128)
        b["runs"]["ar-on-a"]["job_prefill_ns"][-1] = 100
        job = compare(a, b)["job_prefill"]["ar"]["on"]
        self.assertEqual((job["count"], job["median_ns"], job["max_ns"]), (32, 4.5, 100))
        self.assertEqual(job["per_user_median_ns"][-1], 8)
        b["runs"]["ar-on-a"]["outputs"][1] = "changed"
        b["runs"]["mtp-off-a"]["counts"][5] = 127
        self.assertEqual(compare(a, b)["ar_control_stream_matches"], 127)
        self.assertEqual(compare(a, b)["stable_counts"], {"ar": True, "mtp": False})
        with self.assertRaisesRegex(ValueError, "order"):
            compare(a, a)
        b["inputs"] = "other"
        with self.assertRaisesRegex(ValueError, "identity"):
            compare(a, b)

    def test_isolated_switch(self):
        preflight, *jobs = c.commands(Path("/stage/run"), "original")
        self.assertEqual(preflight["env"]["HIP_VISIBLE_DEVICES"], "-1")
        self.assertEqual([j["name"] for j in jobs], list(c.ORDER))
        for mode, flags in (("ar", "0110"), ("mtp", "1001")):
            selected = [j for j in jobs if j["name"].startswith(mode+"-")]
            self.assertEqual("".join(j["env"][c.SWITCH] for j in selected), flags)
        controls = []
        for job in jobs:
            args = list(job["argv"])
            self.assertEqual("--mtp" in args, job["name"].startswith("mtp-"))
            args[args.index("--output")+1] = "trial"
            controls.append(([v for v in args if v != "--mtp"],
                             {k: v for k, v in job["env"].items() if k != c.SWITCH}))
        self.assertEqual(controls, [controls[0]]*8)

    def test_threshold(self):
        score = phase([100, 110], [90, 100], 128)
        self.assertTrue(score["passed"])
        self.assertAlmostEqual(score["candidate"], 256e9/190)
        self.assertEqual(score["spread"], 10)
        self.assertFalse(phase([100, 110], [95, 104], 128)["passed"])
        self.assertFalse(phase([100, 100], [100, 75], 128)["passed"])
        self.assertFalse(phase([100, 125], [80, 100], 128)["passed"])
        for bad in ([0, 100], [1], [1.0, 2], [True, 2]):
            with self.assertRaises(ValueError):
                phase(bad, [1, 2], 128)

    def test_independent_assessments(self):
        for slower, faster in (("tg", "pp"), ("pp", "tg")):
            rows = {}
            for name in c.ORDER:
                row = dict(outputs=list(range(8)), batches=128, singles=0, counts=[128]*8,
                           pp_ns=100, tg_ns=100, wall_ns=200)
                if "-on-" in name:
                    row[slower+"_ns"], row[faster+"_ns"] = 115, 85
                rows[name] = row
            rows["mtp-on-b"]["outputs"][4] = "drift"
            rows["mtp-on-b"]["counts"][4] -= 1
            for mode in ("ar", "mtp"):
                decision = summary(rows, mode)
                self.assertTrue(decision[faster]["passed"])
                self.assertFalse(decision[slower]["passed"])
                self.assertFalse(decision["wall"]["passed"])
                self.assertEqual(decision["stable_counts"], mode == "ar")
                self.assertEqual(decision["within_mode_matches"], 16 if mode == "ar" else 15)
                self.assertEqual(decision["ar_control_matches"], 32 if mode == "ar" else 31)
