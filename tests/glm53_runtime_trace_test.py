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

    def test_fused_projection_inventory_requires_every_layer(self):
        pp = {'Qwen Q8 MMQ': 371, 'GLM Q4_K MMQ': 68,
              'Original BF16 groups': 112, 'Original Q8 K128 groups': 68,
              'Original F32 router groups': 42, 'Qwen Q8 vectors': 1,
              'Routed IQ2 paired F16': 42, 'Routed Q2 scaled F16': 42}
        tg = {'Qwen Q8 vectors': 440, 'GLM Q4_K vectors': 68,
              'Original BF16/F32 vectors': 176, 'Routed IQ2 vectors': 84,
              'Routed Q2 vectors': 42}
        phases = {name: {'stages': [{'name': k, 'calls': v} for k, v in values.items()]}
                  for name, values in [('prefill', pp), ('decode', tg)]}
        result = MODULE.verify_projection_inventory(phases, 'compact', 1)
        self.assertEqual(result['prefill'], 788)
        self.assertEqual(result['prefill_projection_kernel_calls'], 746)
        with self.assertRaises(AssertionError):
            MODULE.verify_projection_inventory(phases, 'mmq', 1)
        with self.assertRaises(AssertionError):
            MODULE.verify_projection_inventory(phases, 'compact', 1, 'wmma')
        pp['Qwen Q8 MMQ'] = 22
        pp['Original Q8 K128 groups'] = 0
        pp['Qwen dense Q8 F16'] = 121
        pp['Qwen dense Q8 I8'] = 296
        dense_phases = {'prefill': {'stages': [{'name': k, 'calls': v} for k, v in pp.items()]},
                        'decode': phases['decode']}
        result = MODULE.verify_projection_inventory(dense_phases, 'compact', 1, 'wmma')
        self.assertEqual(result['prefill'], 788)
        with self.assertRaises(AssertionError):
            MODULE.verify_projection_inventory(dense_phases, 'compact', 1)
        pp['Qwen Q8 MMQ'] = 0
        pp['Flash dense KV expansion'] = 22
        pp['DSA dense WMMA attention'] = 11
        pp['MHA weight expansion'] = pp['MHA cache packing'] = 22
        mha = {'prefill': {'stages': [{'name': k, 'calls': v} for k, v in pp.items()]},
               'decode': {'stages': [dict(x) for x in phases['decode']['stages']]}}
        self.assertEqual(MODULE.verify_projection_inventory(
            mha, 'compact', 1, 'wmma', 'dense-mha')['prefill'], 788)
        with self.assertRaises(AssertionError):
            MODULE.verify_projection_inventory(mha, 'compact', 1, 'wmma')
        mha['decode']['stages'].append({'name': 'DSA dense WMMA attention', 'calls': 1})
        with self.assertRaises(AssertionError):
            MODULE.verify_projection_inventory(mha, 'compact', 1, 'wmma', 'dense-mha')
        mha['decode']['stages'].pop()
        # A latent fallback cannot hide behind the same projection total.
        mha['prefill']['stages'][0]['calls'] = 1
        next(x for x in mha['prefill']['stages'] if x['name'] == 'Flash dense KV expansion')['calls'] -= 1
        with self.assertRaises(AssertionError):
            MODULE.verify_projection_inventory(mha, 'compact', 1, 'wmma', 'dense-mha')
        # Same total projections, but one leaked generic fallback is refused.
        dense_phases['prefill']['stages'][0]['calls'] += 1
        dense_phases['prefill']['stages'][-1]['calls'] -= 1
        with self.assertRaises(AssertionError):
            MODULE.verify_projection_inventory(dense_phases, 'compact', 1, 'wmma')
        phases['prefill']['stages'][-1]['calls'] -= 1
        with self.assertRaises(AssertionError):
            MODULE.verify_projection_inventory(phases, 'compact', 1)

    def test_output_drift_and_early_stop_are_reported(self):
        expected = {'output_ids': [1, 2, 3], 'finish': 'length'}
        actual = {'output_ids': [1, 4, 3], 'finish': 'length'}
        result = MODULE.compare_output(actual, expected)
        self.assertFalse(result['exact_IDs'])
        self.assertEqual(result['matched_prefix_tokens'], 1)
        self.assertEqual(result['candidate_ID_at_difference'], 4)
        actual = {'output_ids': [1, 2], 'finish': 'stop'}
        result = MODULE.compare_output(actual, expected)
        self.assertEqual(result['first_difference_index'], 2)
        self.assertIsNone(result['candidate_ID_at_difference'])
        self.assertFalse(result['same_token_count'])
        self.assertFalse(result['same_finish'])
        self.assertFalse(result['independent_quality_qualification'])
        self.assertTrue(MODULE.compare_output(expected, expected)['exact_IDs'])

    def test_compact_and_original_q4_categories(self):
        self.assertEqual(MODULE.category('void glm53_qwen_dense::DenseF16GEMMKernel<256, 128, 1, 4, 2>(...)'),
                         'Qwen dense Q8 F16')
        self.assertEqual(MODULE.category('void glm53_qwen_dense::W8A8BlockedWmmaGEMMKernel<128, 128, 2, 4, 2>(...)'),
                         'Qwen dense Q8 I8')
        self.assertEqual(MODULE.category('glm53_qwen_dense::QuantizeQ8TiledVec4Kernel(...)'),
                         'Activation packing')
        self.assertEqual(MODULE.category(
            'void glm53_qwen_routed::RoutedF16GEMMKernel<(glm53_qwen_routed::WeightType)16, 128, 64, 2, true>(...)'),
            'Routed IQ2 paired F16')
        self.assertEqual(MODULE.category(
            'void glm53_qwen_routed::RoutedF16GEMMKernel<(glm53_qwen_routed::WeightType)10, 128, 48, 2, false, false, true>(...)'),
            'Routed Q2 scaled F16')
        self.assertEqual(MODULE.category('glm53_qwen_routed::compact_bounds(...)'), 'Expert routing')
        self.assertEqual(MODULE.category('glm53_qwen_routed::PackQ2ScaledRowsKernel(...)'), 'Activation packing')
        self.assertEqual(MODULE.category('void glm53_qwen_mmq::mul_mat_q<(ggml_type)12>(...)'),
                         'GLM Q4_K MMQ')


if __name__ == '__main__':
    unittest.main()
