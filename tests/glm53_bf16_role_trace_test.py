#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check BF16 trace attribution after out-of-order ROCm CSV records."""

import csv
import importlib.util
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "bf16_trace", ROOT / "tools/glm53-bf16-role-trace.py")
READER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(READER)


def trace_rows(broken=False):
    rows = []
    tick = 0

    def add(name):
        nonlocal tick
        rows.append({"Kind": "KERNEL_DISPATCH", "Kernel_Name": name + "()",
                     "Start_Timestamp": str(tick), "End_Timestamp": str(tick + 1)})
        tick += 2

    add("batch_embeddings")
    for _ in range(90):
        add("bf16_group")
        add("hc_split_collapse")
    for group in range(11):
        add("bf16_group")
        add("bf16_group")
        if not broken or group:
            add("latent_store")
    add("embedding_vector")
    # ROCm can report an unrelated fill before an earlier kernel record.
    rows.insert(4, {"Kind": "KERNEL_DISPATCH", "Kernel_Name": "route_fault()",
                    "Start_Timestamp": "1", "End_Timestamp": "2"})
    rows[1], rows[2] = rows[2], rows[1]
    return rows


class Bf16RoleTraceTest(unittest.TestCase):
    def analyze_rows(self, rows):
        with TemporaryDirectory(prefix="glm53-bf16-role-test-") as directory:
            path = Path(directory) / "trace.csv"
            with path.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=("Kind", "Kernel_Name",
                                                          "Start_Timestamp", "End_Timestamp"))
                writer.writeheader()
                writer.writerows(rows)
            return READER.analyze(path, 2048)

    def test_original_first_chunk_role_geometry(self):
        report = self.analyze_rows(trace_rows())
        self.assertEqual(report["total_calls"], 112)
        self.assertEqual(report["total_duration_ns"], 112)
        self.assertEqual(report["roles"]["mhc"]["calls"], 90)
        self.assertEqual(report["roles"]["index_key"]["calls"], 11)
        self.assertEqual(report["roles"]["pool_gate"]["calls"], 11)

    def test_missing_group_terminator_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unexpected BF16 run"):
            self.analyze_rows(trace_rows(broken=True))


if __name__ == "__main__":
    unittest.main()
