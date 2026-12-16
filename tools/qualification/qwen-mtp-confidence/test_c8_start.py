# SPDX-License-Identifier: MIT
"""Counterexamples for physical C8 order checks and sampled reads."""
import copy
import unittest

from c8_pairs import order
from c8_start import group, pairs, preparation, reversed_trials, same_protocol, sample_span


def fake_trials(reverse):
    result = []
    for model in ("q2","q4"):
        for name in order(model, reverse=reverse):
            _, mode, rep, arm = name.split("-")
            # Deliberately slow whichever arm starts the model, with the opposite trend later.
            ns = 120 if len(result) % 8 == 0 else (103 if arm == "bench" else 100)
            result.append(dict(name=name, arm=arm, logical=model+"-"+mode, rep=rep, calls_by_user=[32]*8,
                               accepted=1 if mode == "mtp" else 0, drafted=2 if mode == "mtp" else 0,
                               prepared_ns_by_user=[ns]*8, outputs=list(range(8)),
                               ns=dict(prefill=ns, decode=10, wall=ns+12)))
    return result


class Starts(unittest.TestCase):
    def test_require_complete_timed_stage_reads(self):
        state = dict(available=True, timing_valid=True, submitted=32, bound=32, consumed=32,
                     timed_reads=32, tickets=0, io_outstanding=0, discarded=0, io_failures=0,
                     discarded_bytes=0, prepared_bytes=671088640, consumed_bytes=671088640,
                     reader_active_ns=10, owner_resume_ns=1, observed_wait_ns=400,
                     read_bytes=32, read_calls=1, cache_hits=0)
        info = preparation(dict(preparation=state))
        self.assertEqual(info["reader_active_ns"], 10)
        self.assertEqual(info["observed_wait_ns"], 400)
        for k, v in (("timed_reads", 31), ("io_failures", 1), ("timing_valid", False),
                     ("consumed_bytes", 0), ("reader_active_ns", 0), ("owner_resume_ns", -1)):
            with self.assertRaises(ValueError):
                preparation(dict(preparation={**state, k:v}))

    def test_two_matching_arms_can_both_drift_between_windows(self):
        first = fake_trials(False)
        second = fake_trials(True)
        self.assertEqual(len(reversed_trials(first, second)), 8)
        for field in ("outputs", "calls_by_user", "accepted", "drafted"):
            changed = copy.deepcopy(second)
            for row in changed[2:4]:
                if isinstance(row[field], list):
                    row[field][-1] += 1
                else:
                    row[field] += 1
            with self.assertRaisesRegex(ValueError, "across-window mismatch: "+field):
                reversed_trials(first, changed)
        with self.assertRaisesRegex(ValueError, "missing trial"):
            reversed_trials(first, second[:-1])

    def test_orders_do_not_mix_startup_with_late_or_draft_effects(self):
        old = pairs(fake_trials(False))
        new = pairs(fake_trials(True))
        out = group(old, new)
        self.assertEqual(len(out), 8)
        for model in ("q2","q4"):
            first = out[model+"-ar-a"]
            self.assertTrue(first["first_lower_pp_both"])
            self.assertFalse(out[model+"-ar-b"]["first_lower_pp_both"])
            self.assertFalse(out[model+"-mtp-a"]["first_lower_pp_both"])
        q2, q4 = out["q2-ar-a"]["runs"], out["q4-ar-a"]["runs"]
        self.assertEqual([x["order"] for x in q2], ["AB","BA"])
        self.assertEqual([x["order"] for x in q4], ["BA","AB"])
        self.assertAlmostEqual(q2[1]["b_vs_a_pct"]["prefill"], -100/6)
        self.assertEqual(q2[0]["b_minus_a_prepared_ns"], [-17]*8)
        self.assertEqual(q2[1]["b_minus_a_prepared_ns"], [20]*8)
        with self.assertRaisesRegex(ValueError, "not reversed"):
            group(old, old)

    def test_lost_or_misordered_row(self):
        for field in ("outputs", "calls_by_user", "prepared_ns_by_user"):
            trials = fake_trials(True)
            trials[-1][field].pop()
            with self.assertRaises(ValueError):
                pairs(trials)

    def test_only_order_and_run_directory_can_change(self):
        a = dict(model_assets={}, storage={}, tokens_sha256="a", expected={}, device=4, proof=5,
                 review_sha256="z", boot_id="boot", cpu_limit_mc=100000, minimum_available_memory_bytes=22,
                 label="old", assets={"bench":"/old/bench"}, work=["/old/"+str(i) for i in range(18)])
        b = copy.deepcopy(a)
        b.update(label="new", assets={"bench":"/new/bench"},
                 work=["/new/"+str(i if i<2 else i ^ 1) for i in range(18)])
        same_protocol(a, b)
        for key in ("storage","tokens_sha256","assets","model_assets"):
            trial = dict(b)
            trial[key] = "changed"
            with self.assertRaises(ValueError):
                same_protocol(a, trial)
        b["work"][16], b["work"][17] = b["work"][17], b["work"][16]
        with self.assertRaisesRegex(ValueError, "unmatched adjacent"):
            same_protocol(a, b)

    def test_use_only_matching_ready_offsets(self):
        rows = [[1,0,35,0,None,None], [800,10,40,1,77,500000000],
                [1200,10,70,3,93,1000000000], [1610,13,170,4,0,None]]
        active = sample_span(rows, 10, 13)
        self.assertEqual(active["read_bytes"], 30)
        self.assertEqual(active["major_faults"], 2)
        self.assertEqual(active["median_gpu_busy_pct"], 85)
        self.assertEqual(active["median_gpu_hz"], 750000000)
        self.assertEqual(active["span_ms"], 400)
        with self.assertRaisesRegex(ValueError, "no observed cohort"):
            sample_span(rows, 11, 13)
        for idx, value in enumerate((798, 7, 37, 0, 101, -1)):
            changed = copy.deepcopy(rows)
            changed[2][idx] = value
            with self.assertRaises(ValueError):
                sample_span(changed, 10, 13)
