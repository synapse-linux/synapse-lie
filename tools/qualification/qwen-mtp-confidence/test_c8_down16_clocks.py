# SPDX-License-Identifier: MIT
"""Counterexamples for eight serial turns and shared decode timing."""
import unittest

from c8_down16_clocks import order, summarize, trial


def records():
    rows = [dict(event=kind, scheduler_policy="cold-exclusive") for kind in ("identity", "core_ready")]
    rows.extend(dict(event="job", user=u, prefill_calls=4, prefill_tokens=8192,
                     cached_tokens=0, checkpoint_replayed_tokens=0,
                     queue_ns=u*10, first_token_ns=(u+1)*10, total_ns=100) for u in range(8))
    bucket = dict(calls=32, tokens=65536, duration_ns=80)
    rows.append(dict(event="sample", users=8, output_tokens=1024, warmup=False, wall_ns=100,
                     diagnostics=dict(valid=True, prefill_sizes=[bucket], prefill_ns=80, decode_ns=10)))
    review = dict(name="q2-ar-1-bench", decode_service=dict(duration_ns=10, calls=135),
                  prefill=65536e9/80, decode=1024e9/10, wall=1024e9/100, exact_rows=8,
                  drafts_match=True, counts=[[128, 0, 0]]*8, accepted=0, drafted=0)
    return rows, review


def trials():
    cases = []
    for key in order():
        ar = "-ar-" in key
        wide = "-mtpdown16-" in key
        cost = 9 if wide else 10
        cases.append(dict(name=key, ns=dict(prefill=80, decode=cost, wall=101 if wide else 100),
                          executor_calls=135 if ar else 99, service_ns=cost,
                          calls_by_user=[128]*8 if ar else [91,87,83,87,95,85,81,85],
                          accepted=0 if ar else 330, drafted=0 if ar else 686,
                          queue_ns=list(range(8)), first_token_ns=list(range(1, 9))))
    return cases


class OrdinaryClocks(unittest.TestCase):
    def test_isolated_wins_survive_a_wall_loss(self):
        data = summarize(trials())
        self.assertFalse(data["speed_screen"])
        self.assertEqual(data["effects"]["decode"]["wins"], 4)
        self.assertEqual(data["effects"]["wall"]["wins"], 0)
        self.assertEqual(data["effects"]["prefill"]["pooled_pct"], 0)
        self.assertEqual(data["phases"]["mtpdown16"]["decode"]["pooled"], 1024e9/9)
        self.assertEqual(data["service"]["mtpdown16"]["calls"], 4*99)
        self.assertAlmostEqual(data["service"]["mtpdown16"]["ar_parity_ms_per_call"], 10/99/1e6)
        self.assertEqual(data["service"]["mtpnarrow"]["cohort_delta_vs_ar_ms"], 0)
        self.assertEqual(data["service"]["mtpdown16"]["cohort_delta_vs_ar_ms"], -1/1e6)
        self.assertEqual(data["median_by_user"]["ar"]["first_token_ns"], list(range(1, 9)))

    def test_changed_commands_or_work(self):
        cases = trials()
        for bad in (cases[:-1], list(reversed(cases)), [dict(cases[0], executor_calls=99)]+cases[1:]):
            with self.assertRaises(ValueError):
                summarize(bad)

    def test_require_the_actual_policy_and_cold_population(self):
        self.assertEqual(trial(*records())["ns"]["decode"], 10)
        for field in (0, 1):
            rows, review = records()
            rows[field]["scheduler_policy"] = "fair"
            with self.assertRaisesRegex(ValueError, "scheduler"):
                trial(rows, review)
        for change in (dict(user=1), dict(cached_tokens=1), dict(prefill_calls=3),
                       dict(checkpoint_replayed_tokens=2), dict(queue_ns=30)):
            rows, review = records()
            rows[2].update(change)
            with self.assertRaises(ValueError):
                trial(rows, review)

    def test_never_charge_each_user_for_a_shared_batch(self):
        rows, review = records()
        review["decode_service"]["duration_ns"] *= 8
        with self.assertRaisesRegex(ValueError, "denominators"):
            trial(rows, review)


if __name__ == "__main__":
    unittest.main()
