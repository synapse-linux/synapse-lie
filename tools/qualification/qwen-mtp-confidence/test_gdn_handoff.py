# SPDX-License-Identifier: MIT
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gdn_handoff import handoff, physical_outputs
from gdn_serving import first_tail


def fixture():
    events, log = [], []

    def emit(op, slot, before, inflight, arg, after, issue):
        serial = len(log) + 1
        log.append(f"G01_GDN {serial} {serial} {op} {slot} {before} {inflight} {arg} {after} {issue} 1")

    for cycle, width in enumerate((8, 8, 6)):
        rows = list(range(width))
        events.append(dict(kind="decode_begin", ns=len(log)+1, rows=rows))
        if width == 8:
            for slot in range(1, 9):
                emit("begin", slot, cycle, 0, 40, cycle, cycle+1)
            for slot in range(1, 9):
                keep = 1 if cycle and slot == 8 else 2
                emit("finish", slot, cycle, cycle+1, keep, cycle+1 if keep == 2 else 0, 0)
        else:
            for slot in range(1, 7):
                emit("flush", slot, 2, 0, 40, 0, 0)
        emit("decode", 0, 0, 0, width, 0, 0)
        events.append(dict(kind="decode_end", ns=len(log), rows=rows))
    return events, log


class HandoffTest(unittest.TestCase):
    def test_flush_after_first_tail_is_too_late(self):
        events = [dict(kind=kind, ns=i*10, serial=i, status=0, rows=[[j] for j in range(width)])
                  for i, (kind, width) in enumerate((("decode_begin", 8), ("decode_end", 8),
                                                     ("retired", 1), ("decode_begin", 7),
                                                     ("decode_end", 7)), start=1)]
        events[2]["rows"] = [[7]]
        lines = [f"G01_GDN {i} 15 finish {i} 0 1 2 1 0 1" for i in range(1, 9)]
        lines.extend(f"G01_GDN {i+8} 44 flush {i} 1 0 48 0 0 1" for i in range(1, 8))
        self.assertEqual(first_tail(events, lines)["applied"], 7)
        lines[-1] = lines[-1].replace("44 flush", "51 flush")
        with self.assertRaisesRegex(ValueError, "pending banks"):
            first_tail(events, lines)

    def test_consumed_materialized_and_unobserved(self):
        self.assertEqual(handoff(*fixture(), True),
                         dict(decodes=3, pair_batches=2, chained=8, keep_two=15, keep_one=1,
                              flushes=6, narrower_flushes={"6": 6},
                              pending_at_last_observation=1, records=41))

    def test_controls(self):
        events, log = fixture()
        controls = [log[i-1].replace(f"G01_GDN {i} ", f"G01_GDN {j} ")
                    for j, i in enumerate((17, 34, 41), 1)]
        self.assertEqual(handoff(events, controls, False)["pair_batches"], 0)
        with self.assertRaises(ValueError):
            handoff(events, controls, True)
        with self.assertRaises(ValueError):
            handoff(events, log, False)

    def test_rejects_lost_reordered_late_or_inconsistent_transitions(self):
        events, log = fixture()
        for i, field, wrong in ((0, 9, 2), (1, 4, 1), (8, 7, 1), (16, 7, 7),
                                (17, 5, 0), (34, 2, 33), (34, 4, 8), (34, 8, 2),
                                (35, 10, 0), (36, 4, 2), (40, 7, 8)):
            with self.subTest(i=i, field=field), self.assertRaises(ValueError):
                lines = log.copy()
                row = lines[i].split()
                row[field] = str(wrong)
                lines[i] = " ".join(row)
                handoff(events, lines, True)
        for lines in (log[1:], log[:-1], log + log[-1:], log[:1] + log[2:]):
            with self.assertRaises(ValueError):
                handoff(events, lines, True)

    def test_same_size_corruption_and_incomplete_physical_ids(self):
        with TemporaryDirectory() as tmp:
            root, replies = Path(tmp), []
            for i in range(17):
                key = f"chatcmpl-{i}"
                replies.append(dict(id=key, case="repeat", usage=dict(prompt_tokens=2, completion_tokens=1)))
                meta = dict(request_id=key, retired=True, physical_ids_complete=True, job_id=i,
                            cached_tokens=0, live_cached_tokens=0, prompt_tokens=2, output_tokens=1)
                for kind, body in (("prompt", [1, 2]), ("output", [3]), ("witness", meta)):
                    (root / f"{key}.0.{kind}.json").write_text(json.dumps(body))
            original = physical_outputs(root, replies)
            self.assertEqual(original["ids"], 17)
            (root / "chatcmpl-4.0.output.json").write_text("[5]")
            self.assertNotEqual(physical_outputs(root, replies)["digest"], original["digest"])
            (root / "chatcmpl-16.0.output.json").write_text("[5]")
            with self.assertRaisesRegex(ValueError, "C1 re-entry"):
                physical_outputs(root, replies)
            (root / "chatcmpl-4.0.prompt.json").write_text("[1]")
            with self.assertRaisesRegex(ValueError, "incomplete physical"):
                physical_outputs(root, replies)
