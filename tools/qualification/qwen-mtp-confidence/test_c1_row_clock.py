# SPDX-License-Identifier: MIT
import json
import unittest

from c1_row_clock import compare, reconcile
from row_clock.instrument import instrument
from row_clock.spans import clocks


def line(tag, *values):
    return tag + " " + json.dumps(values)


def prompt():
    rows = [line("G01_TICKET", 1, 32768, 32055, 713, 1, 80150, 80151, 80160, 80161, 80162),
            line("G01_PLE", 0, 1, 32768, 5242880, 1, 80161, 2, 20, 25, 80165, 80168, 80172)]
    for i in range(0, 32055, 8):
        start = 2+20*(i//8)
        n = min(32055-i, 8)
        rows.append(line("G01_BATCH", 1, 0, i, n, start, start+1, start+18,
                         start+19, n, n*320, 2*n, 2, start+1))
    return rows


class ReaderClockTest(unittest.TestCase):
    def test_overlap_intervals_and_cache_hits(self):
        data = [line("G01_TICKET", 1, 4, 2, 1, 1, 34, 36, 40, 42, 51),
                line("G01_BATCH", 1, 0, 0, 1, 2, 4, 30, 33, 1, 320, 22, 22, 6),
                line("G01_BATCH", 1, 1, 1, 1, 3, 5, 23, 24, 1, 320, 16, 16, 6)]
        row, = clocks(data)
        self.assertEqual(row["parts_ns"]["worker_union"], 26)
        self.assertEqual(row["longest_read_union_ns"], 22)
        self.assertEqual(row["sum_pread_ns"], 38)
        self.assertEqual(sum(row["parts_ns"].values()), 41)
        self.assertEqual(row["harvested"], 1)
        for i, bad in ((0, 2), (1, 0), (2, 0), (4, 1), (6, 34), (9, 640), (11, 17), (12, 9)):
            new = json.loads(data[-1].split(" ", 1)[1])
            new[i] = bad
            with self.subTest(field=i), self.assertRaises(ValueError):
                clocks(data[:-1]+[line("G01_BATCH", *new)])

    def test_never_attribute_a_neighbouring_ticket(self):
        rows = prompt() + [line("G01_TICKET", 2, 16, 0, 1, 81000, 81001, 81002, 81003, 81004, 81005)]
        calls = [dict(position=2048, reserved=1, emitted=1, reader_calls=1, service_ns=50,
                      reader_ns=3, stream_ns=22)]
        def match(start):
            return reconcile(rows+[line("G01_TG", 0, 1, start, 81020)], calls, dict(reader_ns=80160))

        first, series = match(80995)
        self.assertEqual(first["bytes"], 10257600)
        self.assertEqual(series[0]["harvested"], 15)
        with self.assertRaisesRegex(ValueError, "ownership"):
            match(81001)
        runs = {k: [dict(series[0])] for k in range(6)}
        runs[3][0]["service_ns"] += 12_000_000
        self.assertEqual(compare(runs)[3]["late_calls"], 1)
        runs[3][0]["reserved"] = 2
        mixed = compare(runs)
        for key in runs:
            self.assertEqual(mixed[key]["late_calls"], 0)
            self.assertEqual(mixed[key]["totals"]["service_ns"], runs[key][0]["service_ns"])
            self.assertEqual(mixed[key]["unmatched_reservations"], [dict(runs[key][0], index=0)])
        runs[5][0]["position"] += 1
        with self.assertRaisesRegex(ValueError, "different decode work"):
            compare(runs)

    def test_reader_revision_is_pinned(self):
        with self.assertRaisesRegex(ValueError, "review clock sites"):
            instrument(b"unknown revision")
