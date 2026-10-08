#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline regression for unordered/overlapping profiler timestamps, no GPU."""
import importlib.util
from pathlib import Path
import unittest

PATH = Path(__file__).resolve().parents[1] / 'tools/analyze-glm53-runtime-trace.py'
SPEC = importlib.util.spec_from_file_location('glm_trace', PATH)
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def row(start, end, grid=256):
    return {'Kernel_Name': 'fixture', 'Start_Timestamp': str(start),
            'End_Timestamp': str(end), 'Grid_Size_X': str(grid),
            'Grid_Size_Y': '1', 'Grid_Size_Z': '1',
            'Workgroup_Size_X': '256', 'Workgroup_Size_Y': '1',
            'Workgroup_Size_Z': '1', 'Scratch_Size': '0', 'VGPR_Count': '16'}


class TraceIntervals(unittest.TestCase):
    def test_unsorted_overlap_and_idle_gap(self):
        actual = MODULE.summarize([row(30, 40), row(5, 15), row(10, 20)])
        self.assertEqual(actual['calls'], 3)
        self.assertEqual(actual['kernel_sum_ns'], 30)
        self.assertEqual(actual['busy_union_ns'], 25)
        self.assertEqual(actual['span_ns'], 35)
        self.assertEqual(actual['gap_ns'], 10)
        self.assertEqual(actual['overlap_sum_minus_union_ns'], 5)
        resource = actual['kernels'][0]['resources'][0]
        self.assertEqual(resource['grid_workgroups'], (1, 1, 1))

    def test_nested_and_touching_intervals(self):
        actual = MODULE.summarize([row(4, 7), row(0, 10), row(10, 13)])
        self.assertEqual(actual['busy_union_ns'], 13)
        self.assertEqual(actual['gap_ns'], 0)
        self.assertEqual(actual['overlap_sum_minus_union_ns'], 3)

    def test_invalid_clock_or_grid_refused(self):
        for value in [row(9, 8), row(-1, 9), row(0, 9, grid=257)]:
            with self.assertRaises(AssertionError):
                MODULE.summarize([value])

    def test_empty(self):
        actual = MODULE.summarize([])
        self.assertEqual(actual['calls'], 0)
        self.assertEqual(actual['span_ns'], 0)
        self.assertEqual(actual['kernel_sum_ns'], 0)

    def test_parallel_demangled_name(self):
        self.assertEqual(MODULE.category(
            'void glm53_index::partial_topk<8192u, 256u, true>(int*, float*, unsigned int, unsigned int)'),
            'DSA parallel selection')
        self.assertEqual(MODULE.category('index_select(int*, float*, unsigned int, unsigned int)'),
                         'DSA serial selection')

    def test_decode_selector_must_match_the_whole_phase(self):
        stages = [{'name': 'DSA scalar scores', 'calls': 1408},
                  {'name': 'DSA parallel selection', 'calls': 1408}]
        MODULE.verify_decode_selection(stages, 'parallel', 128)
        with self.assertRaises(AssertionError):
            MODULE.verify_decode_selection(stages, 'serial', 128)
        stages[1]['calls'] -= 1
        stages.append({'name': 'DSA serial selection', 'calls': 1})
        with self.assertRaises(AssertionError):
            MODULE.verify_decode_selection(stages, 'parallel', 128)
        with self.assertRaises(AssertionError):
            MODULE.verify_decode_selection(stages, 'unknown', 128)


if __name__ == '__main__':
    unittest.main()
