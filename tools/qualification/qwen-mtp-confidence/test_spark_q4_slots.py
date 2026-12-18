# SPDX-License-Identifier: MIT
import unittest

from spark_q4_slots import dispatch, selectors


class SparkQ4Slots(unittest.TestCase):
    def test_prefill_boundaries(self):
        for rows in (1, 8, 47, 1023, 1024, 1268, 2047, 2048):
            with self.subTest(rows=rows):
                leaf = "direct 0 0 2" if rows < 1024 else "grouped 2 1 2"
                shared = "1 1 1" if rows == 2048 else "0 0 0"
                self.assertEqual(selectors(f"G01_Q4 1 {rows} {leaf} {shared}"),
                                 (1, rows, leaf.split()[0]))

    def test_reject_cross_phase(self):
        for row in ("1 8 direct 1 0 2 0 0 0", "0 8 direct 0 0 2 0 0 0",
                    "1 1024 grouped 2 2 2 0 0 0", "1 2048 grouped 2 1 2 1 1 0",
                    "0 1 direct 0 0 2 0 0 0", "1 1023 grouped 2 1 2 0 0 0",
                    "0 9 direct 1 0 2 0 0 0", "invalid"):
            with self.subTest(row=row), self.assertRaises(ValueError):
                selectors("G01_Q4 "+row)

    def test_owner_boundaries(self):
        pp = "G01_Q4 1 1268 grouped 2 1 2 0 0 0"
        tg = "G01_Q4 0 8 direct 1 0 2 0 0 0"
        lines = ["G01_HTTP trace 1 1 0 1 10 6883 1268 0", *([pp]*48),
                 "G01_HTTP trace 2 2 0 1 10 8151 1268 0",
                 "G01_HTTP trace 3 3 0 8 10 8215 1 0", tg,
                 "G01_HTTP trace 4 4 0 8 10 8216 1 0"]
        self.assertEqual(dispatch(lines)["completed_prefill_chunks"], {1268: 1})
        for fault in (lines[1:], lines[:1]+lines[2:], lines+[pp], lines+[tg],
                      lines[:3]+[tg]+lines[3:], lines[:-1], lines[:2]+[pp]+lines[2:]):
            with self.assertRaises(ValueError):
                dispatch(fault)
