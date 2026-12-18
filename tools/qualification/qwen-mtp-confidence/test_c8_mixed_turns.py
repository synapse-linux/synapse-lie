# SPDX-License-Identifier: MIT
"""Mixed cold and restored prompt controls with lossless synthetic event streams."""
from pathlib import Path
import unittest

from c8_mixed_turns import driver, reviewer, trace
from c8_mixed_turns_result import align, intervals


def fixture():
    lines, jobs = [], []
    serial = 0

    def event(kind, key, pos=0, size=0):
        nonlocal serial
        serial += 1
        lines.append(f"G01_HTTP trace {serial} {kind} 0 1 {key} {pos} {size} 0")

    def decode(key, pos):
        event(3, key, pos, 1)
        event(4, key, pos + 1, 1)

    for replay in (False, True):
        limit = 8192 if replay else 2048
        keys = range(5, 13) if replay else range(1, 5)
        lines.append("G01_RAM replay 8 8192 128" if replay else "G01_RAM seed 4 2048 1")
        for key in keys:
            event(0, key)
        for key in keys:
            start = 2048 if key % 2 and replay else 0
            event(9, key)
            event(10, key, start, start)
            event(14 if start else 12, key, start, start)
            for pos in range(start, limit, 2048):
                if key == 7 and pos == 4096:
                    decode(5, 8193)
                event(1, key, pos, 2048)
                lines.append(f"G01_CHUNK {pos+2048} 0 36 0 46 46")
                event(2, key, pos+2048, 2048)
            event(7, key, limit)
            event(8, key, limit)
            if not start:
                event(13, key, limit)
            decode(key, limit)
            n = 2 if key == 5 else 1
            jobs.append(dict(output_tokens=n, decode_calls=n, finish="length"))
        for key in keys:
            event(11, key, limit+(2 if key == 5 else 1))
    return lines, jobs


class MixedTurns(unittest.TestCase):
    def test_reconstruct_turns_from_events(self):
        lines, jobs = fixture()
        observed = trace(lines, jobs)
        turns = intervals(lines, observed)
        self.assertEqual([len(t["begin"]) for t in turns], [3, 4]*4)
        self.assertEqual([t["user"] for t in turns if t["decode_between"]], [7])
        before = next(i for i, line in enumerate(lines) if line.endswith(" 1 0 1 6 4096 2048 0"))
        damaged = lines.copy()
        damaged[before] = damaged[before].replace(" 1 0 1 6 ", " 1 0 1 7 ")
        with self.assertRaises(ValueError):
            intervals(damaged, observed)
        with self.assertRaises(ValueError):
            intervals(lines, dict(observed, suffix_decode_batches=0))

    def test_partial_can_finish_before_earlier_cold_admission(self):
        events = trace(*fixture())
        events["order"][5:7] = [7, 6]
        captures = ["a", "c", "b", "d", "e", "f", "g", "h"]
        self.assertEqual(align(events, captures), list("abcdefgh"))
        with self.assertRaises(ValueError):
            align(events, captures[:-1])
        events["order"][-1] = 5
        with self.assertRaises(ValueError):
            align(events, captures)

    def test_driver_scope(self):
        src = (Path(__file__).resolve().parents[2]/"core-bench.c").read_bytes()
        generated = driver(src)
        self.assertIn(b"users/2", generated)
        self.assertIn(b"2*cohort_stride", generated)
        with self.assertRaises(ValueError):
            driver(generated)

    def test_batch_during_suffix(self):
        expected = trace(*fixture())
        self.assertEqual(expected["suffix_decode_batches"], 1)
        self.assertEqual(expected["restored"], [5, 7, 9, 11])
        self.assertEqual(expected["grants"], [1, 2, 3, 4, 6, 8, 10, 12])
        scope = {"__name__": "review_fixture"}
        exec(compile(reviewer(), "standalone-review.py", "exec"), scope)
        self.assertEqual(scope["trace"](*fixture()), expected)

    def reject(self, before, after):
        lines, jobs = fixture()
        i, = [i for i, line in enumerate(lines) if line.endswith(before)]
        lines[i] = lines[i].removesuffix(before) + after
        with self.assertRaises(ValueError):
            trace(lines, jobs)

    def test_exemption_needs_restore(self):
        self.reject(" 10 0 1 5 2048 2048 0", " 10 0 1 5 0 0 0")
        self.reject(" 14 0 1 5 2048 2048 0", " 12 0 1 5 2048 2048 0")

    def test_second_prompt_between_suffix_chunks(self):
        self.reject(" 1 0 1 5 4096 2048 0", " 1 0 1 6 0 2048 0")
        self.reject(" 1 0 1 5 4096 2048 0", " 12 0 1 6 0 0 0")

    def test_decode_during_cold(self):
        self.reject(" 1 0 1 6 4096 2048 0", " 3 0 1 5 8193 1 0")

    def test_wrong_resume_credit(self):
        self.reject(" 4 0 1 5 8194 1 0", " 4 0 1 5 8195 2 0")

    def test_missing_release_or_dispatch(self):
        self.reject(" 13 0 1 6 8192 0 0", " 13 0 1 6 6144 0 0")
        lines, rows = fixture()
        lines.remove("G01_CHUNK 6144 0 36 0 46 46")
        with self.assertRaises(ValueError):
            trace(lines, rows)
