#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline checks for the Point dispatch audit. No device or model required."""
from pathlib import Path
import runpy
import unittest

replay = runpy.run_path(str(Path(__file__).with_name("report-g01-point-ud.py")))
groups = replay["count_groups"]


class PointCounts(unittest.TestCase):
    def setUp(self):
        self.lines = [f"G01_POINT_HOST group={i}" for i in range(1, 10)]
        self.lines.insert(1, "point=0 depth=0 users=1 warmup=0 output=128 completed")
        self.lines.extend(["point=1 depth=0 users=8 warmup=0 output=128 completed",
                           "G01_POINT_HOST total=108"])

    def test_selected(self):
        self.assertEqual(groups(["runtime diagnostic"] + self.lines), {"C1": 12, "C8": 96})

    def test_missing_and_duplicate(self):
        for i, line in enumerate(self.lines):
            with self.subTest(line=line):
                with self.assertRaises(ValueError):
                    groups(self.lines[:i] + self.lines[i+1:])
                with self.assertRaises(ValueError):
                    groups(self.lines[:i] + [line] + self.lines[i:])

    def test_wrong_boundary(self):
        self.lines[1], self.lines[2] = self.lines[2], self.lines[1]
        with self.assertRaises(ValueError):
            groups(self.lines)

    def test_wrong_width(self):
        self.lines[1] = self.lines[1].replace("users=1", "users=8")
        with self.assertRaises(ValueError):
            groups(self.lines)

    def test_incomplete_group(self):
        self.lines[-1] = "G01_POINT_HOST total=107"
        with self.assertRaises(ValueError):
            groups(self.lines)


class PointDense(unittest.TestCase):
    def setUp(self):
        self.prompt = list(range(2048))
        self.base = [dict(event="input", physical_ids=self.prompt, context_capacity=4096,
                          users=8, depth=0), dict(event="model_loaded", context_capacity=4096, users=8)]
        for rep in range(4):
            self.base.append(dict(event="sample", rep=rep, users=8, warmup=not rep, depth=0,
                                  cache_tokens=0, prefill_tokens_per_user=2048, output_tokens=1024,
                                  finite_frontiers=True, identical_input_peers_verified=True,
                                  prefill_ns=100+rep, decode_ns=200+rep, output_ids=list(range(128)),
                                  prefill_logits_sha256="a"*64, decode_logits_sha256="b"*64,
                                  decode_single_calls=0, decode_batches=128, decode_batch_rows=1024))

    def pair(self, **changes):
        trial = [dict(row, **changes) if row["event"] == "sample" else row for row in self.base]
        return replay["dense_pair"](self.base, trial, self.prompt, 8)

    def test_independent_phase_ranges(self):
        result = self.pair(prefill_ns=51)
        self.assertAlmostEqual(result["prefill"]["change_pct"], 100)
        self.assertFalse(result["prefill"]["ranges_overlap"])
        self.assertTrue(result["decode"]["ranges_overlap"])
        self.assertEqual(result["decode"]["change_pct"], 0)

    def test_uniform_drift_across_every_repetition(self):
        for field, value in (("output_ids", list(reversed(range(128)))),
                             ("prefill_logits_sha256", "d"*64), ("decode_logits_sha256", "c"*64),
                             ("decode_batch_rows", 1023), ("decode_batches", 127),
                             ("decode_single_calls", 1), ("cache_tokens", 2048)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.pair(**{field: value})

    def test_mutated_warmup_and_missing_sample(self):
        for trial in (self.base[:-1], [*self.base[:2], dict(self.base[2], output_ids=[0]*128),
                                      *self.base[3:]]):
            with self.assertRaises(ValueError):
                replay["dense_pair"](self.base, trial, self.prompt, 8)


if __name__ == "__main__":
    unittest.main()
