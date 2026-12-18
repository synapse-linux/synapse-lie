# SPDX-License-Identifier: MIT
import json
import unittest

from spark_q4_short import compare_outputs, fixture, paired_intervals, replacement_cost, server_options
from spark_q4_slots import selectors


class ShortPrefill(unittest.TestCase):
    def test_only_prefill_threshold_moves(self):
        for rows in (511, 512, 739, 803, 1023, 1024):
            leaf = "direct 0 0 2" if rows < 512 else "grouped 2 1 2"
            self.assertEqual(selectors(f"G01_Q4 1 {rows} {leaf} 0 0 0", 512)[2], leaf.split()[0])
        for rows in range(1, 9):
            leaf = "singleton 0 0 1" if rows == 1 else "direct 1 0 2"
            line = f"G01_Q4 0 {rows} {leaf} 0 0 0"
            self.assertEqual(selectors(line, 512), selectors(line))
        for bad in ("1 511 grouped 2 1 2", "1 803 direct 0 0 2", "0 8 grouped 2 1 2"):
            with self.assertRaises(ValueError):
                selectors("G01_Q4 "+bad+" 0 0 0", 512)

    def test_numeric_gates(self):
        rows = []
        for n in (512, 739, 803, 1023):
            rows.extend([dict(rows=n, exact_bf16_words=n*11*3200),
                         dict(rows=n, control_ms=[9., 10.], grouped_ms=[6., 6.]),
                         dict(rows=n, invalid_pick_suppressed=True, upstream_fault_suppressed=True)])
        def check(data):
            return fixture("\n".join(map(json.dumps, data)))
        self.assertEqual(len(check(rows)), 4)
        with self.assertRaises(ValueError):
            check(rows[:-1])
        for i, patch in [(0, dict(exact_bf16_words=1)), (1, dict(rows=739)),
                         (4, dict(control_ms=[8])), (4, dict(control_ms=[float('inf'), 8])),
                         (7, dict(grouped_ms=[7, 11])), (10, dict(grouped_ms=[0, 3])),
                         (2, dict(invalid_pick_suppressed=False)), (11, dict(upstream_fault_suppressed=False))]:
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                check(rows[:i]+[{**rows[i], **patch}]+rows[i+1:])

    def test_match_case_and_cancel(self):
        row = dict(job=1, position=2048, rows=739, status=0, elapsed_ms=6)
        self.assertEqual(paired_intervals([row], [dict(row, elapsed_ms=4)])[0]["grouped_ms"], 4)
        for key in ("position", "job", "rows", "status"):
            with self.assertRaises(ValueError):
                paired_intervals([row], [dict(row, **{key: 8})])

    def test_identity_across_builds(self):
        data = dict(c1={"a": ["b"]}, c8={"a": ["b"]}, replies={"peer": {"cached": 1}},
                    generated_tokens=720, identical_selected_ids=11)
        compare_outputs(data, data.copy())
        for key in data:
            with self.assertRaises(ValueError):
                compare_outputs(data, dict(data, **{key: None}))
        options = ["/control/server", "--port", "53000", "--management-port", "53001", "--diagnostics"]
        other = ["/new/server", "--port", "52000", "--management-port", "52001", "--diagnostics"]
        self.assertEqual(server_options(options), server_options(other))
        self.assertNotEqual(server_options(options), server_options(other + ["--mtp"]))

    def test_cold_capture_clock(self):
        def event(i, kind):
            return i, i*1000000, kind, 0, [(11, 0, 0, 0)]
        trace = [event(i, k) for i, k in enumerate([12]+[1, 2]*4+[7, 8, 1, 2, 7, 8, 13])]
        self.assertEqual(replacement_cost(trace), dict(exclusive_ms=15, provider_ms=5,
                                                     capture_ms=[1, 1], other_ms=8))
        for bad in (trace[:-1], trace[1:], trace[:10]+trace[11:],
                    trace[:10]+[event(10, 3)]+trace[10:]):
            with self.assertRaises(ValueError):
                replacement_cost(bad)
