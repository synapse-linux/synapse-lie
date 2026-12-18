# SPDX-License-Identifier: MIT
"""CPU-only negative controls for time denominators and indivisible C8 prefill turns."""
import unittest

from halo_release_audit import (check_cohort, decode_cost, id_hash, rates, serial_order,
                                walk_case)
from test_c8_serial import events


class SerialTurns(unittest.TestCase):
    def test_all_owners(self):
        turns, _ = serial_order(events())
        self.assertEqual([x["width"] for x in turns], list(range(1, 9)))
        self.assertEqual([len(x["chunk_ends"]) for x in turns], [4]*8)

    def test_forbidden_event_between_chunks(self):
        for kind in (0, 1, 3, 5, 6, 12, 13):
            rows = events()
            i = next(i for i, s in enumerate(rows) if s.startswith("G01_HTTP trace 12 "))
            rows[i] = f"G01_HTTP trace 12 {kind} 0 1 2 0 2048 0"
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                serial_order(rows)

    def test_wrong_resume_width_or_missing_event(self):
        for new in ("G01_HTTP trace 19 3 0 2 1 8192 1 0 2 8192 1 0", ""):
            with self.subTest(new=new), self.assertRaises(ValueError):
                serial_order([new if s.startswith("G01_HTTP trace 19 ") else s for s in events()])

    def test_user_bindings(self):
        inputs = [dict(user=i, physical_ids=[i]*8192, physical_ids_sha256=id_hash([i]*8192))
                  for i in range(8)]
        jobs = [dict(user=i, warmup=False, output_ids=[i]*128) for i in range(8)]
        ref = dict(inputs=[x["physical_ids_sha256"] for x in inputs],
                   outputs=[id_hash(x["output_ids"]) for x in jobs])
        check_cohort(inputs, jobs[::-1], ref)
        for group, key, wrong in ((jobs, "user", 6), (inputs, "user", 0), (jobs, "warmup", True),
                                  (jobs, "output_ids", [2]*128), (inputs, "physical_ids", [7]*2048),
                                  (inputs, "physical_ids_sha256", ref["inputs"][5])):
            old = group[-1][key]
            group[-1][key] = wrong
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_cohort(inputs, jobs, ref)
            group[-1][key] = old


class Clocks(unittest.TestCase):
    def test_pool_equal_work_by_elapsed_time(self):
        self.assertEqual(rates([60, 120])["pooled"], 80)
        for series in ([], [0], [-1], [float("inf")], [float("nan")]):
            with self.assertRaises(ValueError):
                rates(series)

    def test_fewer_calls_can_take_more_time(self):
        modes = {m: dict(samples=[dict(calls=n, ns=dict(decode=ns))])
                 for m, n, ns in (("ar", 130, 10_000_000_000), ("mtp", 100, 11_000_000_000))}
        result = decode_cost(modes)
        self.assertEqual(result["mtp_break_even_ms"], 100)
        self.assertEqual(result["mtp_ms"], 110)
        self.assertLess(result["tg_delta_pct"], 0)
        modes["ar"]["samples"] *= 2
        with self.assertRaises(ValueError):
            decode_cost(modes)

    def test_prevent_cumulative_prompt_count_and_restore_inflation(self):
        rows, originals = [], []
        for i in range(1, 129):
            row = dict(frontier=i*2048, retained_matches_published=128, unified_matches_published=128,
                       unified_matches_retained=128)
            for name in ("published", "retained", "unified"):
                row[name] = dict(pp=1024 if name == "unified" and i > 4 else 2048,
                                 tg=32, drafted=0, accepted=0, snapshot_capture_ns=10**9,
                                 snapshot_restore_ns=10**9 if i > 1 else 0)
            rows.append(row)
            originals.append(dict(prompt_tokens=i*2048, prefill_tps=2048, decode_tps=32,
                                  draft_offered=0, draft_accepted=0, replay_ms=0,
                                  matches_historical_output="True"))
        result = walk_case(rows, originals)
        self.assertEqual(result["arms"]["unified"]["pp"]["seconds"], 252)
        self.assertEqual(result["arms"]["unified"]["checkpoint_s"], 255)
        self.assertEqual(sum(v["pp"]["slower"] for v in result["bands_end_k"].values()), 124)
        self.assertEqual(result["bands_end_k"]["8"]["pp"]["slower"], 0)
        for key in ("unified_matches_retained", "frontier"):
            with self.assertRaises(ValueError):
                walk_case([*rows[:-1], dict(rows[-1], **{key: 0})], originals)
        with self.assertRaises(ValueError):
            walk_case(rows, originals[::-1])


if __name__ == "__main__":
    unittest.main()
