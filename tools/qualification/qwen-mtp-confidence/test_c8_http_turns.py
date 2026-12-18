# SPDX-License-Identifier: MIT
"""Mutation tests for the HTTP witness. No server, device or socket needed."""
from pathlib import Path
import tempfile
import unittest

import c8_http_turns as client
from c8_http_turns_review import PEERS, RESUMED, schedule


def scenario(fault=None):
    counts = dict.fromkeys(client.fixture(), 1)
    counts.update(victim=4, suffix=4, replacement=3)
    rows, result = [], {}

    def event(kind, job, pos=0, size=0, status=0):
        serial = len(rows)//2+1
        jobs = sorted(job) if isinstance(job, set) else [job]
        fields = " ".join(f"{j} {pos[j] if isinstance(pos, dict) else pos} {size} {status}" for j in jobs)
        rows.extend([f"G01_HTTP tick {serial} {10*serial}",
                     f"G01_HTTP trace {serial} {kind} {status} {len(jobs)} {fields}"])
        return serial

    def restore(job):
        event(9, job)
        event(10, job, 1, 1)
        event(14, job, 1, 1)

    def chunk(job, pos):
        event(1, job, pos, 1)
        event(2, job, pos+1, 1)

    def cold(job):
        event(0, job)
        event(12, job)
        chunk(job, 0)
        event(13, job, 1)

    cold(1)
    event(11, 1, 1)
    event(0, 2)
    restore(2)
    event(11, 2, 1)
    for k in sorted(PEERS):
        cold(k)
    event(3, PEERS, 1, 1)
    event(4, PEERS, 2, 1)
    event(0, 9)
    result["seven"] = event(12, 9)
    event(1, 9, 0, 1)
    result["eight"] = event(0, 10)
    event(2, 9, 1, 1)
    if fault == "decode":
        event(3, PEERS, 2, 1)
    if fault == "cold":
        event(12, 10)
    result["second"] = event(1, 9, 1, 1)
    result["disconnect"] = result["second"]*10 + (20 if fault == "late" else 1)
    event(2, 9, 1, 0, 4)
    event(13, 9, 1, 0, 4)
    result["retired"] = event(11, 9, 1, 0, 4)
    if fault == "false hit":
        event(14, 10, 1, 1)
    restore(10)
    chunk(10, 1)
    event(0, 11)
    if fault == "suffix":
        event(12, 11)
    event(3, PEERS, 2, 1)
    event(4, PEERS, 3, 1)
    chunk(10, 2)
    chunk(10, 3)
    event(12, 11)
    for pos in range(2 if fault == "short" else 3):
        chunk(11, pos)
    event(13, 11, pos+1)
    event(3, RESUMED, {**dict.fromkeys(RESUMED, 3), 10: 4}, 1)
    event(4, RESUMED, {**dict.fromkeys(RESUMED, 4), 10: 5}, 2 if fault == "credit" else 1)
    for k in sorted(RESUMED):
        event(11, k, 5 if k == 10 else 4)
    cold(12)
    event(11, 12, 1)
    return rows, result, counts


class Turns(unittest.TestCase):
    def test_serial(self):
        record = schedule(*scenario())
        self.assertEqual((record["peak"], record["wide"], len(record["suffix_batches"])), (8, 1, 1))

    def test_mutations(self):
        for fault, reason in (("decode", "decode inside"), ("cold", "overlapping cold"),
                              ("late", "disconnect"), ("false hit", "unvalidated"),
                              ("suffix", "overlapping cold"), ("short", "early release"),
                              ("credit", "credit")):
            with self.subTest(fault=fault), self.assertRaisesRegex(ValueError, reason):
                schedule(*scenario(fault))

    def test_partial_record(self):
        lines, result, counts = scenario()
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"witness"
            prefix = "\n".join(lines[:2*result["second"]])
            path.write_text(prefix)
            self.assertIsNone(client.observed(path, 1, 9, 2))
            path.write_text(prefix+"\n")
            self.assertEqual(client.observed(path, 1, 9, 2), result["second"])
        with self.assertRaisesRegex(ValueError, "unfinished"):
            schedule(lines[:-1], result, counts)

    def test_bind(self):
        for api, mgmt in ((40000, 40000), (0, 40000), (40000, 65536)):
            with self.assertRaises(ValueError):
                client.arguments("server", "weights", api, mgmt, "ar")
        common = client.arguments("server", "weights", 40000, 40001, "ar")
        self.assertEqual(common.count("127.0.0.1"), 2)
        self.assertEqual(common+["--mtp"], client.arguments("server", "weights", 40000, 40001, "mtp"))


if __name__ == "__main__":
    unittest.main()
