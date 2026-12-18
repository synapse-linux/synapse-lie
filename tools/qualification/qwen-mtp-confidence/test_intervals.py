# SPDX-License-Identifier: MIT
"""Host-only trace reconstruction. No model or GPU required."""
import json
import unittest

from intervals import ACQUIRE, ADMITTED, PP_BEGIN, PP_END, RELEASE, RETIRED, TG_BEGIN, TG_END
from intervals import samples, timeline


def fixture(exclusive):
    events = []

    def append(kind, rows):
        serial = len(events)+1
        ns = 95 if kind in (PP_END, TG_END) else 0
        events.append([serial, kind, serial*100, ns, 0, rows])

    jobs = list(range(31, 39))
    for j in jobs:
        append(ADMITTED, [[j, 0, 0, 0]])
    for j in jobs:
        if exclusive:
            append(ACQUIRE, [[j, 0, 0, 0]])
        for start in range(0, 8192, 2048):
            append(PP_BEGIN, [[j, start, 2048, 0]])
            append(PP_END, [[j, start+2048, 2048, 0]])
        if exclusive:
            append(RELEASE, [[j, 8192, 0, 0]])
    for i in range(128):
        append(TG_BEGIN, [[j, 8192+i, 1, 0] for j in jobs])
        append(TG_END, [[j, 8193+i, 1, 0] for j in jobs])
    for j in jobs:
        append(RETIRED, [[j, 8320, 0, 0]])
    return events


def encode(events, exclusive=True, lost=0):
    head = [2 if exclusive else 0, len(events), lost, 128]
    return ["G01_INTERVALS "+json.dumps(head)] + ["G01_EVENT "+json.dumps(e) for e in events]


class TestIntervals(unittest.TestCase):
    def test_paired_begins_and_ends(self):
        for exclusive in (False, True):
            chunks, batches, _ = timeline(encode(fixture(exclusive), exclusive), 8192, exclusive)
            self.assertEqual(len(chunks), 32)
            self.assertEqual(chunks[-1]["frontier"], 8192)
            self.assertEqual(chunks[-1]["user"], 7)
            self.assertEqual(batches, [(8, 95)]*128)

    def test_decode_while_cold(self):
        events = fixture(True)
        i = next(i for i, e in enumerate(events) if e[1] == TG_BEGIN)
        events[i-1][1] = 5
        with self.assertRaisesRegex(ValueError, "decode inside"):
            timeline(encode(events), 8192, True)

    def test_wrong_owner_and_early_release(self):
        events = fixture(True)
        events[8][5][0][0] += 1
        with self.assertRaisesRegex(ValueError, "non-FIFO"):
            timeline(encode(events), 8192, True)
        events = fixture(True)
        events[11][1] = RELEASE
        with self.assertRaisesRegex(ValueError, "early release"):
            timeline(encode(events), 8192, True)

    def test_trace_loss_and_wrong_frontier(self):
        with self.assertRaisesRegex(ValueError, "coverage"):
            timeline(encode(fixture(True), lost=1), 8192, True)
        events = fixture(True)
        events[10][5][0][1] += 1
        with self.assertRaisesRegex(ValueError, "frontier"):
            timeline(encode(events), 8192, True)

    def test_clock_samples_exclude_adjacent_calls(self):
        status = dict(started_monotonic_ns=100, peak_cpu_mc=70000,
                      hwmon=[dict(s=i/10, cpu_mc=68000, edge_mc=58000,
                                  ppt_uw=42000000, sclk_hz=i*1000000) for i in range(25)])
        chunks = [dict(start_ns=100, end_ns=300000100), dict(start_ns=400000100, end_ns=500000100)]
        self.assertEqual(samples(chunks, status), 70000)
        self.assertEqual(chunks[0]["samples"], 2)
        self.assertEqual(chunks[0]["sclk_hz"], 1500000)
        self.assertIsNone(chunks[1]["ppt_uw"])


if __name__ == "__main__":
    unittest.main()
