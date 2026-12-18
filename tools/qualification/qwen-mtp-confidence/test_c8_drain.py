# SPDX-License-Identifier: MIT
"""Fixed-cohort counterexamples for cold ownership and the C8 drain."""
from unittest import TestCase

from c8_drain import PP, TG, USERS, batches, progress
from test_c8_target_shapes import cohort


def events():
    lines = []
    position = {i: PP for i in USERS}

    def event(kind, ids, units):
        fields = " ".join(f"{i} {position[i]} {units} 0" for i in ids)
        lines.append(f"G01_HTTP trace {len(lines)+1} {kind} 0 {len(ids)} {fields}")

    def decode(ids):
        event(3, ids, 1)
        for i in ids:
            position[i] += 1
        event(4, ids, 1)
        for i in ids:
            if position[i] == PP+TG:
                event(11, [i], 0)

    for line in cohort():
        kind, width = map(int, line.split()[3:6:2])
        if kind == 3:
            decode(USERS[:width])
        elif kind != 4:
            lines.append(line)
    while position[8] < PP+TG:
        decode([i for i in USERS if position[i] < PP+TG])
    return lines


class Drain(TestCase):
    def test_equal_output_at_different_boundaries(self):
        calls, grants, extra = batches(events(), False)
        self.assertEqual(extra, [0]*8)
        self.assertEqual([g["width"] for g in grants], USERS)
        ledger = [[TG, 0, 0]]*8
        population, data = progress(calls, [10]*len(calls), ledger)
        self.assertEqual(population[996]["emitted"], list(range(128, 120, -1)))
        self.assertEqual(data["first_finish"]["remaining"], list(range(8)))
        self.assertEqual(data["drain"]["service_ns"], 70)
        self.assertEqual(data["drain"]["single_service_ns"], 10)
        self.assertEqual(data["frontiers"][-1]["service_ns"], 1350)
        self.assertEqual(data["frontiers"][0]["emitted"], list(range(71, 63, -1)))
        with self.assertRaisesRegex(ValueError, "ledger"):
            progress(calls, [10]*len(calls), [[127, 1, 1]]+ledger[1:])

    def test_credit_and_retirement(self):
        valid = events()
        for i, old, new in ((18, "8192 1", "8192 2"), (19, "8193 1", "8194 1"),
                            (30, "8193 1", "8192 1"), (-1, "8320 0", "8319 0")):
            lines = valid.copy()
            lines[i] = lines[i].replace(old, new)
            with self.subTest(event=i), self.assertRaises(ValueError):
                batches(lines, False)
        with self.assertRaisesRegex(ValueError, "missing retirement"):
            batches(valid[:-1], False)

    def test_foreign_chunk_or_decode_inside_prompt(self):
        for kind in (1, 3):
            lines = events()
            lines[11] = f"G01_HTTP trace 12 {kind} 0 1 2 0 2048 0"
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                batches(lines, False)
