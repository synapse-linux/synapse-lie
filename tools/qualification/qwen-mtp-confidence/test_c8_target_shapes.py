# SPDX-License-Identifier: MIT
"""Counterexamples for eight-row launch accounting and serial cold ownership."""
from unittest import TestCase

from c8_host_calls import host_calls
from c8_target_shapes import full, prompt_audit, target
from c8_serial_compare import intervals


def cohort():
    events = []

    def add(kind, ids, pos=0, tokens=0):
        fields = " ".join(f"{i} {pos} {tokens} 0" for i in ids)
        events.append(f"G01_HTTP trace {len(events)+1} {kind} 0 {len(ids)} {fields}")

    for i in range(1, 9):
        add(0, [i])
    for i in range(1, 9):
        add(12, [i])
        for offset in range(0, 8192, 2048):
            add(1, [i], offset, 2048)
            add(2, [i], offset+2048, 2048)
        add(13, [i], 8192)
        add(3, range(1, i+1), 8192, 1)
        add(4, range(1, i+1), 8193, 1)
    return events


class Targets(TestCase):
    def test_batch_return_and_geometry(self):
        rows = ["G01_HTTP trace 9 3 0 8", "HOST_SHAPE 0 230 640 1 10 32 8 1 0",
                "HOST_CALL 9 2 00000000", "G01_HTTP trace 10 4 0 8"]
        self.assertEqual(host_calls(rows)[9], [(230, 20480, 8, 10, 32, 8, 1, 0)]*2)
        for bad in (rows[1:], rows[:-1], rows[:2]+rows[3:], rows+rows, rows[:2]+rows[1:],
                    [*rows[:2], "HOST_CALL 9 2 00000001", rows[-1]],
                    [*rows[:2], "HOST_CALL 8 2 00000000", rows[-1]],
                    [*rows[:2], "HOST_ERROR incomplete launch trace", *rows[2:]]):
            with self.assertRaises(ValueError):
                host_calls(bad)

    def test_equal_embedding_sizes(self):
        def row(op):
            return op, op, (4096, 1, 1, 256, 1, 1)

        rows = [row(k) for k in ("EmbedKernel", full.stages.DRAFT, "MtpHiddenVec4Kernel",
                                 "EmbedKernel", "Q2DownRowsKernel")]
        self.assertEqual(target(rows, 16), rows[3:])
        for bad in (rows[1:], rows+rows[-2:], rows+[rows[1]], rows[:1]+rows[2:]):
            with self.assertRaises(ValueError):
                target(bad, 16)

    def test_cold_turns_and_accepted_outputs(self):
        rows = cohort()
        grants = intervals(rows)
        counts = [[90, 86, 38]]*8
        audit = prompt_audit(rows, grants, counts)
        self.assertEqual((audit["chunks"], audit["decode_rows"], audit["output_ids"]), (32, 720, 1024))
        with self.assertRaises(ValueError):
            prompt_audit(rows, grants, counts[:-1]+[[91, 86, 38]])
        for i, kind, owner in ((11, 3, 1), (11, 1, 2), (11, 13, 1), (11, 12, 2)):
            changed = rows.copy()
            changed[i] = f"G01_HTTP trace {i+1} {kind} 0 1 {owner} 2048 2048 0"
            with self.assertRaises(ValueError):
                prompt_audit(changed, grants, counts)
