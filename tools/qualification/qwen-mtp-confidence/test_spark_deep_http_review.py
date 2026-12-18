# SPDX-License-Identifier: MIT
"""Counterexamples for eight-slot capacity versus actual scheduler work."""
import unittest

from spark_deep_http_review import physical, schedule


class DeepTrace(unittest.TestCase):
    def setUp(self):
        self.lines = [
            "G01_HTTP trace 1 1 0 1 9 0 2 0",
            "G01_HTTP begin 2", "G01_INPUT 2 413 514",
            "G01_QSA pp 2 12 7 64000 20000 100000",
            "G01_HTTP end 0", "G01_HTTP trace 2 2 0 1 9 2 2 0",
            "G01_HTTP trace 3 3 0 2 1 90 1 0 9 2 1 0",
            "G01_QSA pp 8 12 0 64000 25000 100000",
            "G01_HTTP trace 4 4 0 2 1 91 1 0 9 3 1 0",
            "G01_HTTP id 9 300", "G01_HTTP id 1 20",
            "G01_HTTP trace 5 3 0 1 9 3 1 0",
            "G01_QSA tg 1 12 0 32000 0 0", "G01_HTTP id 9 129",
            "G01_HTTP trace 6 4 0 1 9 4 1 0",
        ]

    def test_capacity_is_not_prefill(self):
        prompts, ids, probe = physical(self.lines, {1: 1, 9: 2}, 7, 8)
        self.assertEqual(prompts, {9: [413, 514]})
        self.assertEqual(ids[9], [300, 129])
        self.assertEqual(probe["descriptor_counts"], dict(pp=1, cohort_sizing=1, tg=1))

    def test_masks_and_missing_input(self):
        for i, old, bad in [(2, "514", ""), (3, "12 7", "12 0"), (3, "12 7", "11 7"),
                            (7, "12 0", "12 7"), (7, "pp 8", "pp 2"), (12, "12 0", "12 7"),
                            (9, "300", "-1")]:
            lines = self.lines.copy()
            lines[i] = lines[i].replace(old, bad)
            with self.subTest(row=i, mutation=bad), self.assertRaises(ValueError):
                physical(lines, {1: 1, 9: 2}, 7, 8)
        with self.assertRaisesRegex(ValueError, "cohort sizing"):
            physical(self.lines[:6]+self.lines[7:], {1: 1, 9: 2}, 7, 8)

    def test_denies_second_prompt_or_decode_between_chunks(self):
        trace = [(1, 10, 0, 0, [(1, 0, 0, 0)]), (2, 20, 0, 0, [(2, 0, 0, 0)]),
                 (3, 30, 12, 0, [(1, 0, 0, 0)]), (4, 40, 1, 0, [(1, 0, 2048, 0)]),
                 (5, 50, 2, 0, [(1, 2048, 2048, 0)])]
        for kind, reason in [(12, "cold FIFO"), (1, "interleaved"), (3, "decode inside")]:
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, reason):
                schedule(trace+[(6, 60, kind, 0, [(2, 0, 1, 0)])], {}, 8, {})


if __name__ == "__main__":
    unittest.main()
