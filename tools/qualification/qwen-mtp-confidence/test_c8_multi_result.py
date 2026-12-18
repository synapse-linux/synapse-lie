# SPDX-License-Identifier: MIT
"""Counterexamples for eight four-chunk turns. No GPU or model calls."""
import unittest
from copy import deepcopy

import c8_multi_result as multi
from test_c8_fixed_2k import trials


class FourChunkResult(unittest.TestCase):
    def test_denominators_are_per_phase(self):
        fixed = multi.fixed
        old = fixed.summary(trials())
        new = fixed.summary(trials(), prompt_tokens=8192)
        for arm in fixed.ARMS:
            a = old["phases"][arm]
            b = new["phases"][arm]
            self.assertEqual(b["prefill"]["pooled"], 4*a["prefill"]["pooled"])
            self.assertEqual(b["decode"], a["decode"])
            self.assertEqual(b["wall"], a["wall"])
        with self.assertRaisesRegex(ValueError, "unsupported prompt"):
            fixed.summary(trials(), prompt_tokens=4096)

    def test_mean_service_not_total_for_unequal_repetitions(self):
        rows = trials()
        for row in rows:
            row["service_ns"] = row["ns"]["decode"]
        full, narrow = multi.parity(rows).values()
        self.assertAlmostEqual(full["mean_ms"], 10000/103)
        self.assertAlmostEqual(full["parity_ms"], 10000/103)
        self.assertEqual(full["cohort_delta_ms"], 0)
        self.assertAlmostEqual(narrow["mean_ms"], 8000/103)
        self.assertEqual(narrow["cohort_delta_ms"], -2000)
        rows[0]["service_ns"] += 1
        with self.assertRaisesRegex(ValueError, "scopes"):
            multi.parity(rows)

    def test_count_every_shared_interval_once(self):
        parts = dict(start=[[i, i, 4] for i in range(1, 8)],
                     full=[[8, 8, 9] for _ in range(121)],
                     tail=[[i, i, 6] for i in range(7, 0, -1)])
        totals = multi.stage_totals(parts)
        self.assertEqual(totals["full"]["tokens"], 968)
        self.assertEqual(totals["full"]["ns"], 1089)
        for stage, item, value in (("start", 0, 2), ("full", 0, 7),
                                   ("full", 1, 9), ("tail", 2, 0)):
            corrupt = deepcopy(parts)
            corrupt[stage][0][item] = value
            with self.assertRaises(ValueError):
                multi.stage_totals(corrupt)

    def test_exclusivity_covers_all_four_chunks_for_each_fifo_owner(self):
        from test_c8_serial import events

        lines = [line for line in events() if line.startswith("G01_HTTP trace ")]
        turns = multi.fixed.serial.intervals(lines)
        self.assertEqual(len(turns), 8)
        for turn in turns:
            ends = turn["chunk_ends"]
            self.assertEqual(len(ends), 4)
            # Replace an event in place so the sequence number check cannot
            # mask an unexpected grant, chunk or new decode at a boundary.
            for index in (turn["grant"], *ends):
                for event, message in (("3 0 1 1 8192 1 0", "overlap"),
                                       (f"1 0 1 {turn['owner'] % 8 + 1} 0 2048 0", "owner")):
                    bad = lines.copy()
                    bad[index] = f"G01_HTTP trace {index+1} {event}"
                    with self.subTest(owner=turn["owner"], index=index, event=event):
                        with self.assertRaisesRegex(ValueError, message):
                            multi.fixed.serial.intervals(bad)

    def test_isolate_decode_even_if_wall_is_slower(self):
        rows = trials()
        for row in rows:
            arm = row["name"].split("-")[1]
            row["ns"] = dict(prefill=40_000_000, decode=10_000_000, wall=52_000_000)
            if arm == "mtpnarrow":
                row["ns"] = dict(prefill=44_000_000, decode=8_000_000, wall=55_000_000)
        self.assertEqual(multi.phase_changes(rows), dict(prefill=4, decode=-2, other=1, wall=3))
        with self.assertRaisesRegex(ValueError, "unbalanced"):
            multi.phase_changes(rows[1:])
