# SPDX-License-Identifier: MIT
"""Counterexamples for the integrated reader. No GPU or model."""
import unittest

from c1_q2_integrated import BASE, FLAGS, RESTORED, id_hash, state_trial, switches
from c1_q2_boundary import CONTROL, FRONTIERS, paired_timings
from test_q2_ssd_restart import fixture


def records(phase):
    n = 10240 if phase == "seed" else 12288
    tokens = list(range(n))
    reuse = RESTORED[phase]
    hot = phase == "full"
    rows = fixture(hot)
    identity, ready, physical, job, sample, drain, _ = rows
    identity.update(synthetic=False, build_id=BASE, context_capacity=262273, prefill_capacity=2048,
                    rope_scaling="yarn2", ssd_quota_bytes=1200 << 20)
    physical.update(physical_ids=tokens, physical_ids_sha256=id_hash(tokens), prompt_tokens=n)
    job.update(prompt_tokens=n, prefill_tokens=n-reuse, prefill_calls=(n-reuse)//2048,
               cached_tokens=reuse, ssd_cached_tokens=reuse, cache_restore_ns=int(bool(reuse)))
    sample.update(ssd_hits=int(bool(reuse)), ssd_misses=int(not reuse))
    counts = [0 if hot else 1, 1]
    def plan(pre, dec):
        return dict(abi=2, provider="qwen-dense", supported=True, fingerprint="sample",
                    host_dispatch_observed=bool(dec), entries=[
                        dict(phase=p, dispatch_count=c, observed_route_mask=str(c))
                        for p, c in (("prefill", pre), ("decode", dec))])
    ready["kernel_plan"] = plan(0, 0)
    rows.insert(5, dict(event="kernel_dispatch", kernel_plan=plan(*counts)))
    return rows, tokens, job.copy(), phase, {"file": {"bytes": drain["disk_bytes"]}}


class Integrated(unittest.TestCase):
    def test_require_the_real_event_stream(self):
        for phase in RESTORED:
            args = records(phase)
            summary, extra = state_trial(*args)
            self.assertTrue(summary["policy_ok"] and extra["transfer_ok"] and all(summary["exact"]))
            self.assertEqual(extra["host_dispatch"]["prefill"], int(phase != "full"))
            args[0].pop(5)
            with self.assertRaises(ValueError):
                state_trial(*args)

    def test_restore_cannot_hide_work(self):
        args = records("full")
        args[0][5]["kernel_plan"]["entries"][0].update(dispatch_count=1, observed_route_mask="1")
        with self.assertRaises(ValueError):
            state_trial(*args)
        args = records("partial")
        args[0][3]["checkpoint_replayed_tokens"] = 10240
        with self.assertRaises(ValueError):
            state_trial(*args)

    def test_preserve_negative_results(self):
        args = records("partial")
        args[0][3].update(prefill_calls=2, output_ids=[0]*128)
        summary, _ = state_trial(*args)
        self.assertFalse(summary["policy_ok"])
        self.assertEqual(summary["exact"], [False, True])
        args = records("seed")
        args[0][6]["errors"] = 1
        self.assertFalse(state_trial(*args)[0]["policy_ok"])

    def test_require_unset_and_distinct_overrides(self):
        for arm in ("ar", "auto"):
            switches({}, arm)
            with self.assertRaises(ValueError):
                switches({FLAGS+"HC": "0"}, arm)
        switches({FLAGS+"PANEL16": "1"}, "panel")
        switches({FLAGS+"HC": "1"}, "hc")
        switches({FLAGS+"HC": "1", FLAGS+"PANEL16": "1"}, "both")
        for arm in ("panel", "both"):
            with self.assertRaises(ValueError):
                switches({FLAGS+"HC": "1"}, arm)

    def test_anchors_do_not_enter_pairs(self):
        samples = [[dict(pp=1 if arm == "ar" else 100 + (arm == "both"), tg=30)
                    for _ in FRONTIERS] for arm in CONTROL]
        for row in paired_timings(samples):
            self.assertEqual(row["pp"]["ar"], [1, 1])
            self.assertEqual(row["pp"]["auto"], [100]*4)
            self.assertTrue(row["pp"]["passed"])
        for bad in (samples[:-1], samples[:-1]+[samples[-1][:-1]]):
            with self.assertRaises(ValueError):
                paired_timings(bad)
