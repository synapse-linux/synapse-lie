# SPDX-License-Identifier: MIT
import unittest

from c8_measure import extent_counts, remaining, survey


class C8Measure(unittest.TestCase):
    def test_logical_spans(self):
        layout = dict(relative_start=-3, page_bytes=4096, tensor_pages=68,
                      runs=[[6, 0, 1], [32, 8, 2], [1, 9, 1]])
        self.assertEqual(extent_counts({0, 2, 3, 34, 35, 67}, layout),
                         dict(encoded_missing=4, encoded_extents=3, encoded_logical_bytes=65*4096))
        with self.assertRaises(ValueError):
            extent_counts({68}, layout)
        layout["runs"].pop()
        with self.assertRaises(ValueError):
            extent_counts(set(), layout)

    def test_straddling_row(self):
        # Row 12 spans pages 0 and 1. Row 13 still needs page 1.
        rows = {12, 13}
        out = remaining(rows, {0, 1}, {0}, {0, 1})
        self.assertEqual((out["issued_pages"], out["issued_missing"]), (1, 1))
        self.assertEqual((out["spared_pages"], out["spared_missing"]), (1, 1))
        out = remaining(rows, {0, 1}, {1}, {0})
        self.assertEqual((out["issued_pages"], out["issued_missing"]), (2, 1))
        self.assertEqual(out["spared_pages"], 0)
        out = remaining(rows, {0, 1}, {0, 1}, {0})
        self.assertEqual((out["issued_pages"], out["spared_missing"]), (0, 1))

    def test_sample(self):
        n, sig, pages, psig = survey.PREDICTED[0]
        ple = [0, 1, 32768, 5242880, 10, 50, 41]
        page = [1, 11, 40, pages, 1, psig, 0, (n+7)//8]
        job = [1, n, n, 2, n-2, (n-2)*320, sig, "9"+"0"*((n-1)//4), "1"+"0"*((pages-1)//4)]
        record = survey.check_sample(0, ple, page, job)
        self.assertEqual(record["survey_ns"], 29)
        for i in range(7):
            bad = job.copy()
            bad[i] -= 1
            with self.assertRaises(ValueError):
                survey.check_sample(0, ple, page, bad)
        with self.assertRaises(ValueError):
            survey.indices("8", 3)
        with self.assertRaises(ValueError):
            survey.indices("00", 3)
        page[2] = 45
        with self.assertRaises(ValueError):
            survey.check_sample(0, ple, page, job)
