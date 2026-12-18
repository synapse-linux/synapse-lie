# SPDX-License-Identifier: MIT
import unittest

from c1_chunk_experts import STAGES, captures, compare, ids


def fixture(chunk, compact):
    lines = []
    for pos in range(0, 2048, chunk):
        lines.append(f"G01_MOE {pos} {chunk} 1 {int(compact)} 0 0 2 0")
        lines.append(f"G01_RETIRE {pos} {chunk} 0 0 1 0 3")
        for stage, width in (STAGES | {"inject": 12}).items():
            size = 2 if stage == "down" and compact else 4
            for i in range(pos, pos + chunk, 64):
                raw = f"{i+size:064x}"
                half = f"{i+2:064x}" if size == 4 and stage in ("gate", "down") else "-"
                lines.append(f"G01_EXPERT {stage} {i} {width} {size} {raw} {half}")
        lines.append(f"G01_CHUNK {pos+chunk} 0")
    return lines


class ExpertTests(unittest.TestCase):
    def test_rounding_is_distinct(self):
        a, _, _ = captures(fixture(2048, True), 2048)
        b, _, _ = captures(fixture(512, False), 512)
        report = compare(a, b)
        self.assertNotIn("unequal", report["down"])
        self.assertEqual(report["down"]["unequal_after_rounding"], 0)
        self.assertEqual(report["gate"]["unequal"], 0)
        b["down", 1024] = (*b["down", 1024][:3], "f"*64)
        self.assertEqual(compare(b, a)["down"]["unequal_after_rounding"], 1)

    def test_positions_layout_and_missing_stage(self):
        x = fixture(512, False)
        for faulty in (x[:2]+x[3:], x[:3]+x[2:], [x[0].replace("512", "2048")]+x[1:],
                       [row.replace(" 25600 4 ", " 25600 2 ") for row in x],
                       [row.replace(" 12 4 ", " 8 4 ") for row in x]):
            with self.assertRaises(ValueError):
                captures(faulty, 512)

    def test_exact_stream_length_and_position(self):
        tokens = [7]*128
        self.assertEqual(ids(tokens, tokens[:-1]+[0]), {"first":128, "different":1})
        with self.assertRaises(ValueError):
            ids(tokens, tokens[:-1])
