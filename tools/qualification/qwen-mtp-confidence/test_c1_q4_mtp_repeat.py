# SPDX-License-Identifier: MIT
"""Counterexamples for repeated-request diagnosis."""
import unittest

from c1_q4_mtp_repeat import MS, after_first_token, environment, group, read_bounds
from c1_q4_mtp_quad import capacity


class RepeatTest(unittest.TestCase):
    def test_masked_build_and_inference_environments(self):
        fixed = dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib")
        for env in (dict(HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="-1"),
                    dict(LIE_DIAG_F32_LONG_QUAD="1")):
            step = dict(env=env)
            environment(step, {**fixed, **env})
            for wrong in (fixed, {**fixed, **env, "LIE_EXTRA":"1"}, {**fixed, **env, "LANG":"it_IT"}):
                with self.assertRaisesRegex(ValueError, "environment"):
                    environment(step, wrong)

    def test_post_token_polls_require_both_brackets(self):
        rows = [[t, int(t >= 12), t*10, 0, t, t*MS] for t in range(15)]
        job = dict(total_ns=10*MS, first_token_ns=5*MS)
        # Latest possible first token is 8 ms. Earliest end is 12 ms.
        result = after_first_token(rows, 1, 2*MS, 14*MS, job)
        self.assertEqual(result, dict(polls=3, read_bytes=20, after_token_ns=5*MS,
                                      busy_pct=10, freq1_hz=10*MS))
        self.assertEqual(after_first_token(rows[:12], 1, 2*MS, 13*MS, job), result)
        self.assertIsNone(after_first_token(rows[::4], 1, 2*MS, 14*MS, job))
        rows[10][5] = None
        with self.assertRaisesRegex(ValueError, "GPU sample"):
            after_first_token(rows, 1, 2*MS, 14*MS, job)

    def test_publication_is_after_counter(self):
        # Size grows at polls 2 and 12. The second growth can race the read
        # of its own counter, so only poll 13 closes the upper bound.
        rows = [[t, 0 if t < 2 else 1 if t < 12 else 2, t*10] for t in range(15)]
        self.assertEqual(read_bounds(rows, None, 1, 2, 10*MS, 2*MS), [70, 120])
        self.assertEqual(read_bounds(rows[:13], None, 1, 2, 10*MS, 2*MS), [70, None])
        self.assertEqual(read_bounds(rows[:13], rows[14], 1, 2, 10*MS, 2*MS), [70, 130])
        self.assertEqual(read_bounds(rows[:12], rows[14], 1, 2, 10*MS, 2*MS), [0, 130])
        with self.assertRaisesRegex(ValueError, "duration"):
            read_bounds(rows, None, 1, 2, 12*MS, 2*MS)

    def test_unknown_is_distinct_from_zero(self):
        rows = [[0, 0, 5], [1, 1, 5], [2, 1, 5]]
        self.assertEqual(read_bounds(rows, None, 1, 2, MS, 0), [0, None])
        self.assertEqual(read_bounds(rows, [4, 2, 5], 1, 2, MS, 0), [0, 0])
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            read_bounds(rows, [4, 2, 4], 1, 2, MS, 0)

    def test_one_repeat_outlier_is_not_a_process_median(self):
        runs = {}
        for label in "abcd":
            runs["control-"+label] = [dict(pp_ns=100, tg_ns=100) for _ in range(4)]
            runs["quad-"+label] = [dict(pp_ns=n, tg_ns=100) for n in (110, 125, 99, 99)]
        gate = dict(median_pp_gain_pct=0.1, improving_pairs=3, max_tg_loss_pct=2)
        self.assertFalse(group(runs, [0], gate)["passes"])
        self.assertTrue(group(runs, [1, 2, 3], gate)["passes"])
        for j in runs["quad-d"][1:3]:
            j["tg_ns"] = 104
        self.assertFalse(group(runs, [1, 2, 3], gate)["passes"])

    def test_no_profiler_budget(self):
        policy = dict(min_free_bytes=300 << 30, max_run_bytes=72 << 20, stores=0, ssd_max_bytes=0,
                      profiler_scratch_bytes=0, campaign_limit_bytes=28 << 30)
        initial = dict(available_bytes=(300 << 30) + (72 << 20), logical_bytes=0,
                       profiler_bytes=0, profiler_limit_bytes=0, remaining_bytes=72 << 20,
                       closeout_bytes=4 << 20, min_free_bytes=300 << 30, campaign_limit_bytes=28 << 30,
                       campaign_headroom_bytes=0, campaign_bytes=(28 << 30) - (72 << 20))
        self.assertEqual(capacity(policy, initial, stage_mib=72, scratch_mib=0), [])
        with self.assertRaises(ValueError):
            capacity(policy, dict(initial, profiler_bytes=1), stage_mib=72, scratch_mib=0)
        with self.assertRaises(ValueError):
            capacity(policy, initial)
