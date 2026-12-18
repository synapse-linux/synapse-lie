# SPDX-License-Identifier: MIT
import unittest

from c1_q2_split_restart import ORDER, reconcile, restored


def hit(n):
    return dict(prompt_tokens=14336, cached_tokens=n, ssd_cached_tokens=n, live_cached_tokens=0,
                prefill_tokens=14336-n, prefill_calls=(14336-n)//2048, cache_restore_ns=1,
                checkpoint_replayed_tokens=0)


class RestartTests(unittest.TestCase):
    def setUp(self):
        self.before = dict.fromkeys(ORDER[:11], "original")
        self.after = dict.fromkeys(ORDER[9:], "original")
        self.sample = dict(ssd_hits=1, ssd_misses=0)
        self.drain = dict(pending=0, errors=0, skipped=0, writes=0)

    def test_exact_coverage(self):
        self.assertEqual(len(reconcile(self.before, self.after)), 15)
        for missing in ORDER[9:]:
            resumed = self.after.copy()
            del resumed[missing]
            with self.assertRaises(ValueError):
                reconcile(self.before, resumed)

    def test_overlap_requires_same_result(self):
        self.after["ssd-late-partial"] = "drift"
        with self.assertRaises(ValueError):
            reconcile(self.before, self.after)

    def test_full_restore_cannot_recompute_or_replay(self):
        self.assertEqual(restored("full", hit(14336), self.sample, self.drain)["calls"], 0)
        for k in ("checkpoint_replayed_tokens", "prefill_calls", "prefill_tokens", "live_cached_tokens"):
            with self.assertRaises(ValueError):
                restored("full", dict(hit(14336), **{k: 1}), self.sample, self.drain)

    def test_partial_suffix_and_drain(self):
        drain = dict(self.drain, writes=1)
        self.assertEqual(restored("partial", hit(8192), self.sample, drain)["computed"], 6144)
        with self.assertRaises(ValueError):
            restored("partial", hit(6144), self.sample, drain)
        for k in ("pending", "skipped", "errors"):
            with self.assertRaises(ValueError):
                restored("partial", hit(8192), self.sample, dict(drain, **{k: 1}))
