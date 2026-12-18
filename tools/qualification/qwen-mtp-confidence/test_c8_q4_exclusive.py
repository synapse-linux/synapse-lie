# SPDX-License-Identifier: MIT
"""No model. Verify the cohort controls and the scheduler witness."""
import unittest
from pathlib import Path

import c8_q4_exclusive as exclusive
from c8_q4_exclusive_result import compare, latency


class Exclusive(unittest.TestCase):
    def test_queue_and_first_output_have_separate_clocks(self):
        jobs = [dict(user=i, queue_timing_valid=True, queue_ns=10*i, first_token_ns=10*i+8,
                     total_ns=90) for i in range(8)]
        result = latency(jobs)
        self.assertEqual(result["queue_ns"][0], 0)
        self.assertEqual(result["first_token_ns"][-1], 78)
        for change in (dict(user=0), dict(queue_timing_valid=False), dict(first_token_ns=None),
                       dict(first_token_ns=69), dict(total_ns=77)):
            with self.assertRaises(ValueError):
                latency(jobs[:-1]+[{**jobs[-1], **change}])

    def test_only_loaded_cold_policy(self):
        module = exclusive.reviewer()
        cold = {"scheduler_policy": "cold-exclusive"}
        fair = {"scheduler_policy": "fair"}
        module.policy(cold, [cold])
        for requested, loaded in (({}, [{}]), (fair, [fair]), (cold, [fair]),
                                  (cold, []), (cold, [{}]), (cold, [cold, cold])):
            with self.assertRaisesRegex(ValueError, "policy"):
                module.policy(requested, loaded)

    def test_both_mode_orders_change_only_name_and_output(self):
        root = Path("/fixture")
        model = "/host/ds4-launcher/models/gguf/Q4.gguf"
        m = exclusive.reviewer()
        all_runs = m.commands(root, model)
        self.assertEqual(len(set(m.ORDER)), 16)
        self.assertEqual([x["name"] for x in all_runs[1:]], list(m.ORDER))
        for reverse, start in ((False, 1), (True, 9)):
            prior = exclusive.backed.reviewer(repeat=reverse).commands(root, model)
            self.assertEqual(all_runs[0], prior[0])
            for new, old in zip(all_runs[start:start+8], prior[1:], strict=True):
                self.assertEqual(new["name"][:-1], old["name"][:-1])
                self.assertNotIn("--scheduler", new["argv"])
                expected = [v.replace(old["name"]+".jsonl", new["name"]+".jsonl")
                            for v in old["argv"]]
                self.assertEqual(new, dict(old, name=new["name"], argv=expected))


class TimingGate(unittest.TestCase):
    def setUp(self):
        def trial(on):
            return dict(outputs=list(range(8)), counts=[[128, 0, 0]]*8,
                        pp_ns=80 if on else 100, tg_ns=105 if on else 100,
                        wall_ns=200, singles=1, batches=127, job_prefill_ns=[10]*8)
        self.runs = {name: trial("-on-" in name) for name in exclusive.ORDER}
        self.control = {name: trial(False) for name in exclusive.FIRST}

    def test_prefill_can_pass_despite_slower_decode(self):
        result = compare(self.runs, self.control)
        self.assertEqual(result["ar_control_stream_matches"], 128)
        self.assertEqual(result["qualifies"]["ar"], {"pp": True, "tg": False})

    def test_a_single_slow_pair_in_reverse_order_fails_only_that_mode(self):
        self.runs["mtp-on-d"]["pp_ns"] = 101
        result = compare(self.runs, self.control)
        self.assertGreater(result["series"][1]["modes"]["mtp"]["pp"]["change"], 0)
        self.assertFalse(result["qualifies"]["mtp"]["pp"])
        self.assertTrue(result["qualifies"]["ar"]["pp"])

    def test_control_variation_can_outweigh_two_positive_pairs(self):
        self.runs["ar-off-c"]["pp_ns"] = 200
        result = compare(self.runs, self.control)
        self.assertFalse(result["qualifies"]["ar"]["pp"])

    def test_stream_and_draft_drift_invalidate_timing_wins(self):
        self.runs["ar-on-c"]["outputs"][4] = -1
        self.runs["mtp-off-b"]["counts"][5] = [125, 3, 5]
        result = compare(self.runs, self.control)
        self.assertEqual(result["ar_control_stream_matches"], 127)
        self.assertFalse(result["qualifies"]["ar"]["pp"])
        self.assertFalse(result["qualifies"]["mtp"]["pp"])


if __name__ == "__main__":
    unittest.main()
