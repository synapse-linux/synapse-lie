# SPDX-License-Identifier: MIT
"""Counterexamples for the automatic RAM diagnostic, without GPU access."""
from pathlib import Path
import unittest

from c8_ram_driver import driver, LOOP, PRIME
from c8_ram_result import trace


def fixture():
    lines, rows = [], []
    seq = 0

    def event(kind, job, position=0, size=0):
        nonlocal seq
        seq += 1
        lines.append(f"G01_HTTP trace {seq} {kind} 0 1 {job} {position} {size} 0")

    for replay in (False, True):
        start, stop = (6144, 8192) if replay else (0, 6144)
        lines.append("G01_RAM replay 8 8192 128" if replay else "G01_RAM seed 8 6144 1")
        for i in range(1, 9):
            job = i + 8*replay
            event(0, job)
            event(9, job)
            event(10, job, start, start)
            event(14 if replay else 12, job, start, start)
            for pos in range(start, stop, 2048):
                event(1, job, pos, 2048)
                lines.append(f"G01_CHUNK {pos+2048} 0 36 0 46 46")
                event(2, job, pos+2048, 2048)
            event(7, job, stop)
            event(8, job, stop)
            if not replay:
                event(13, job, stop)
            event(3, job, stop, 1)
            event(4, job, stop+1, 1)
            event(11, job, stop+1)
            rows.append(dict(output_tokens=1, decode_calls=1, finish="length"))
    return lines, rows


class Ram(unittest.TestCase):
    def test_driver_scope(self):
        source = (Path(__file__).resolve().parents[2]/"core-bench.c").read_bytes()
        modified = driver(source)
        self.assertEqual(modified.replace(PRIME.encode(), LOOP.encode()), source)
        with self.assertRaises(ValueError):
            driver(modified)

    def test_consumed(self):
        result = trace(*fixture())
        self.assertEqual(result["restored"], list(range(9, 17)))
        self.assertEqual(len(result["seed_routes"]), 24)
        self.assertEqual(len(result["suffix_routes"]), 8)
        self.assertEqual(result["gaps"], [1]*7)

    def reject(self, before, after, reason):
        lines, rows = fixture()
        self.assertTrue(any(x.endswith(before) for x in lines))
        with self.assertRaisesRegex(ValueError, reason):
            trace([x.replace(before, after) if x.endswith(before) else x for x in lines], rows)

    def test_lookup_without_restore(self):
        self.reject(" 10 0 1 9 6144 6144 0", " 10 0 1 9 0 0 0", "wrong restore")

    def test_exemption_on_miss(self):
        self.reject(" 12 0 1 1 0 0 0", " 14 0 1 1 6144 6144 0", "unconfirmed cache")

    def test_cold_on_hit(self):
        self.reject(" 14 0 1 9 6144 6144 0", " 12 0 1 9 0 0 0", "unexpected cold")

    def test_recomputed_prefix(self):
        self.reject(" 1 0 1 9 6144 2048 0", " 1 0 1 9 0 2048 0", "prefix replay")

    def test_overlapping_decode(self):
        self.reject(" 1 0 1 1 2048 2048 0", " 3 0 1 1 2048 1 0", "decode inside")

    def test_mismatched_dispatch(self):
        self.reject("G01_CHUNK 8192 0 36 0 46 46", "G01_CHUNK 6144 0 36 0 46 46", "orphan")

    def test_credit(self):
        self.reject(" 4 0 1 9 8193 1 0", " 4 0 1 9 8194 2 0", "decode credit")
