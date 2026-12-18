# SPDX-License-Identifier: MIT
import unittest

from c1_release import contrast, pressure, verify_point


class FirstFrontierTest(unittest.TestCase):
    def test_pressure_requires_monotone_command_counters(self):
        state = dict(seconds=12, peak_cpu_mc=78000, lowest_available_memory_bytes=1024,
                     vm_before=dict(counters=dict(pgmajfault=1, pgscan_kswapd=50, pswpout=5)),
                     vm_after=dict(counters=dict(pgmajfault=3, pgscan_kswapd=60, pswpout=5)))
        self.assertEqual(pressure(state)["system_delta"], dict(pgmajfault=2, pgscan_kswapd=10, pswpout=0))
        state["vm_after"]["counters"]["pswpout"] = 0
        with self.assertRaisesRegex(ValueError, "counter reset"):
            pressure(state)

    def test_loss_needs_both_repetitions_below_both_controls(self):
        self.assertTrue(contrast([100, 89, 95, 102])["separated_loss"])
        self.assertFalse(contrast([100, 89, 97, 102])["separated_loss"])
        self.assertFalse(contrast([95, 89, 95, 102])["separated_loss"])
        self.assertEqual(contrast([100, 99, 99, 99])["pairs_pct"][1], 0)
        with self.assertRaises(ValueError):
            contrast([100, 0, 100, 100])

    def test_meter_requires_incremental_physical_work(self):
        point = dict(point=1, prompt_tokens=4096, cached_tokens=2048, prefill_tokens=2048, output_tokens=128,
                     prefill_ns=2_000_000_000, prefill_tps=1024, decode_ns=4_000_000_000, decode_tps=32,
                     prefill_scope="core_sync_elapsed", restore_method="snapshot", replayed_tokens=0)
        job = dict(prompt_tokens=4096, prefill_tokens=2048, output_tokens=128, output_ids=list(range(128)),
                   finish="length", warmup=0, prefill_calls=1, checkpoint_replayed_tokens=0,
                   checkpoint_prefill_ns=point["prefill_ns"], checkpoint_decode_ns=point["decode_ns"])
        verify_point(point, job, 1)
        for field, value in (("cached_tokens", 0), ("prefill_tps", 2048), ("prefill_scope", "kernel"),
                             ("replayed_tokens", 1), ("restore_method", "none"), ("decode_tps", 33)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_point({**point, field: value}, job, 1)
        for field, value in (("output_ids", job["output_ids"][:-1]), ("checkpoint_replayed_tokens", 1),
                             ("warmup", 1), ("checkpoint_prefill_ns", 1)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify_point(point, {**job, field: value}, 1)
