# SPDX-License-Identifier: MIT
"""Counterexamples for eight serial prompt owners on the shared core."""
import unittest

from c8_serial import trace
from c8_serial_result import audit_probes, check_decode
from test_c1_hc_start import marks


def events():
    lines = []
    serial = 0

    def event(kind, rows):
        nonlocal serial
        serial += 1
        data = " ".join(f"{job} {pos} {size} 0" for job, pos, size in rows)
        lines.append(f"G01_HTTP trace {serial} {kind} 0 {len(rows)} {data}")

    for job in range(1, 9):
        event(0, [(job, 0, 0)])
    for job in range(1, 9):
        event(12, [(job, 0, 0)])
        for end in range(2048, 8193, 2048):
            event(1, [(job, end-2048, 2048)])
            lines.append(f"G01_CHUNK {end} 0 0 46 0 0")
            if end == 8192:
                lines.extend(marks(True))
            event(2, [(job, end, 2048)])
        event(13, [(job, 8192, 0)])
        # One row may advance by more than one token under speculation.
        event(3, [(i, 8192+job-i, 1) for i in range(1, job+1)])
        event(4, [(i, 8193+job-i, 1) for i in range(1, job+1)])
    for advance in range(1, 129, 2):
        begin = [(i, 8192+advance+8-i, 2) for i in range(1, 9) if advance+8-i < 128]
        event(3, begin)
        event(4, [(i, min(pos+2, 8320), min(2, 8320-pos)) for i, pos, _ in begin])
    for job in range(1, 9):
        event(11, [(job, 8320, 0)])
    return lines


class Serial(unittest.TestCase):
    def test_complete(self):
        result = trace(events())
        self.assertEqual(result["gaps"], [1]*7)
        self.assertEqual(result["widths"][:8], list(range(1, 9)))
        self.assertEqual(len(result["routes"]), 32)

    def test_positions_and_credits(self):
        rows = events()
        counts = [[n+(129-n)//2] for n in range(8, 0, -1)]
        check_decode(rows, counts)
        for bad in ("1 8194 1 0", "1 8194 2 0"):
            altered = [s.replace("1 8193 1 0", bad) if " 4 0 1 " in s else s for s in rows]
            with self.assertRaises(ValueError):
                check_decode(altered, counts)
        with self.assertRaises(ValueError):
            check_decode(rows, counts[::-1])
        first_pair = next(i for i, line in enumerate(rows) if " 3 0 2 1 8193 1 0 " in line)
        rows[first_pair] = rows[first_pair].replace(" 3 0 2 1 8193 1 0 ", " 3 0 1 ")
        with self.assertRaisesRegex(ValueError, "missing eligible"):
            check_decode(rows, counts)

    def test_independent_route_checks(self):
        left, right = trace(events()), trace(events())
        with self.assertRaises(ValueError):
            audit_probes({"a": left, "b": right})
        right["routes"] = [[36, 0, 46, 46] for _ in range(32)]
        self.assertEqual(audit_probes({"a": left, "b": right})["equal_logits"], 8)
        right["routes"][12][0] -= 1
        with self.assertRaises(ValueError):
            audit_probes({"a": left, "b": right})

    def test_fail_closed(self):
        for bad in (events()[1:], events()[:-1],
                    [line for line in events() if not line.startswith("G01_PART 5 ")]):
            with self.assertRaises(ValueError):
                trace(bad)

    def test_no_interference(self):
        for replacement in ("3 0 1 1 8192 1 0", "1 0 1 3 0 2048 0", "13 0 1 2 8192 0 0"):
            rows = events()
            i = next(i for i, line in enumerate(rows) if line.endswith("1 0 1 2 2048 2048 0"))
            rows[i] = rows[i].split(" 1 0 1 2 ")[0] + " " + replacement
            with self.assertRaises(ValueError):
                trace(rows)
