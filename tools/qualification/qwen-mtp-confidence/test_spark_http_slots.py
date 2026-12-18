# SPDX-License-Identifier: MIT
"""Counterexamples for physical C1 versus C8 transcript matching."""
import unittest

from spark_http_slots import streams


def single(fault=None):
    rows = []
    serial = 0

    def trace(job, kind, pos=0, size=0):
        nonlocal serial
        serial += 1
        rows.extend([f"G01_HTTP tick {serial} {serial}",
                     f"G01_HTTP trace {serial} {kind} 0 1 {job} {pos} {size} 0"])

    for job in range(1, 12):
        first = 1 if job == 2 else job
        trace(job, 0)
        if fault == "overlap":
            trace(job+1, 0)
        if fault == "cache":
            trace(job, 14, 1, 1)
        trace(job, 1, 0, 1)
        rows.append(f"G01_INPUT 1 {first}")
        trace(job, 2, 1, 1)
        trace(job, 1, 1, 1)
        rows.append(f"G01_INPUT 2 {99 if fault == 'prefix' else first} 0")
        trace(job, 2, 2, 1)
        trace(job, 3, 2, 1)
        if fault != "lost":
            rows.append(f"G01_HTTP id {job} {job if fault == 'duplicate' else first}")
        trace(job, 4, 3, 1)
        trace(job, 11, 3)
    return rows


class SparkSlots(unittest.TestCase):
    def test_exact_input_and_output(self):
        pairs = streams(single(), 1)
        self.assertEqual(len(pairs), 10)
        self.assertEqual(sum(map(len, pairs.values())), 11)

    def test_bad_controls(self):
        for fault in ("overlap", "cache", "prefix", "lost", "duplicate"):
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                streams(single(fault), 1)


if __name__ == "__main__":
    unittest.main()
