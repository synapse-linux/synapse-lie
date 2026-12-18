# SPDX-License-Identifier: MIT
import json
import unittest

from c1_intervals import c1_calls
from c1_order import contrast


def service():
    # 64 two-token calls with 90 ns of service per 200 ns cycle.
    records = [(0, 0, 0, 0), (1, 0, 2048, 0), (2, 2048, 2048, 80)]
    for i in range(64):
        records.extend([(3, 2048+i*2, 2, 0), (4, 2050+i*2, 2, 90)])
    records.append((11, 2176, 0, 0))
    lines = ["G01_INTERVALS " + json.dumps([0, len(records), 0, 64])]
    for i, (kind, pos, tokens, ns) in enumerate(records, 1):
        event = [i, kind, i*100, ns, 0, [[1, pos, tokens, 0]]]
        lines.append("G01_EVENT " + json.dumps(event))
    return lines, dict(decode_calls=64, checkpoint_decode_ns=12800, output_tokens=128)


class Trace(unittest.TestCase):
    def test_wait_must_be_contained(self):
        lines, job = service()
        stage = dict(ple_dependency_probe=True, event="stage_finish_wait", status=0,
                     io_status=0, rows=32, clock_valid=True, start_ns=409, end_ns=498,
                     submitted_ns=403, ready_ns=484)
        lines.extend([json.dumps(stage, separators=(",", ":")),
                      json.dumps(dict(stage, end_ns=502), separators=(",", ":"))])
        result = c1_calls(lines, job)
        self.assertEqual(result["decode_service_ns"], 5760)
        self.assertEqual(result["outside_decode_service_ns"], 7040)
        self.assertEqual(result["small_stages"], 2)
        self.assertEqual(result["small_inside_decode"], 1)
        self.assertEqual(sum(result["wait_by_call_ns"]), 75)

    def test_incomplete_or_duplicate_trace(self):
        lines, job = service()
        with self.assertRaisesRegex(ValueError, "missing trace"):
            c1_calls(lines[:-1], job)
        lines[10] = lines[9]
        with self.assertRaisesRegex(ValueError, "event order"):
            c1_calls(lines, job)

    def test_overlapping_calls(self):
        lines, job = service()
        lines[5] = "G01_EVENT " + json.dumps([5, 3, 500, 0, 0, [[1, 2048, 2, 0]]])
        with self.assertRaisesRegex(ValueError, "overlap"):
            c1_calls(lines, job)

    def test_decode_timer_underflow(self):
        lines, job = service()
        job["checkpoint_decode_ns"] = 5759
        with self.assertRaisesRegex(ValueError, "exceeds timer"):
            c1_calls(lines, job)

    def test_failed_first_order_remains_failed(self):
        a = dict(order="ABBAABBA", passed=False,
                 pp=dict(control=[1000]*4, candidate=[2000]*4, paired_pct=[100]*4),
                 tg=dict(control=[40]*4, candidate=[38, 40, 40, 40], paired_pct=[-5, 0, 0, 0]))
        b = dict(a, order="BAABBAAB", passed=True,
                 tg=dict(control=[40]*4, candidate=[40]*4, paired_pct=[0]*4))
        for earlier, later in ((a, b), (b, a)):
            result = contrast(earlier, later)
            self.assertFalse(result["passed_both"])
            self.assertEqual(result["worst_tg_pct"], -5)
            self.assertEqual(result["tg_median_pct"], 0)
            self.assertEqual(sorted(r["pp_extra_ms"] for r in result["first_use"]), [-1024, 1024])
        with self.assertRaisesRegex(ValueError, "order unchanged"):
            contrast(a, a)
