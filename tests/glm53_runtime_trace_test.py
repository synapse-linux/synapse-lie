#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline regression for unordered/overlapping profiler timestamps, no GPU."""
import importlib.util
import copy
import hashlib
from pathlib import Path
import struct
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
    def test_index_wmma_requires_new_prefill_path_only(self):
        names = {'DSA index F32 query packing': 77,
                 'DSA index WMMA scores': 77,
                 'DSA prefill scores': 0}
        phases = {'prefill': {'stages': [dict(name=k, calls=v) for k, v in names.items()]},
                  'decode': {'stages': []}}
        self.assertEqual(MODULE.category('index_scores_wmma16(...)'),
                         'DSA index WMMA scores')
        self.assertEqual(MODULE.category('index_pack_query_halves(...)'),
                         'DSA index F32 query packing')
        self.assertEqual(MODULE.verify_index_wmma(phases, 8)['matrix_score_calls'], 77)
        phases['prefill']['stages'][1]['calls'] -= 1
        with self.assertRaises(AssertionError):
            MODULE.verify_index_wmma(phases, 8)
        phases['prefill']['stages'][1]['calls'] += 1
        phases['decode']['stages'].append({'name': 'DSA index WMMA scores', 'calls': 1})
        with self.assertRaises(AssertionError):
            MODULE.verify_index_wmma(phases, 8)

    def test_index_refinement_requires_both_kernels_in_prefill(self):
        names = {'DSA index F32 query packing': 77,
                 'DSA index WMMA scores': 77,
                 'DSA index refinement threshold': 77,
                 'DSA index exact refinement': 77}
        phases = {'prefill': {'stages': [dict(name=k, calls=v) for k, v in names.items()]},
                  'decode': {'stages': []}}
        self.assertEqual(MODULE.category('index_refine_scores(...)'),
                         'DSA index exact refinement')
        self.assertEqual(MODULE.verify_index_wmma(phases, 8, True)['refinement_calls'], 77)
        phases['prefill']['stages'][-1]['calls'] -= 1
        with self.assertRaises(AssertionError):
            MODULE.verify_index_wmma(phases, 8, True)

    def test_input_scaled_index_bound_requires_its_own_kernels(self):
        names = {'DSA index F32 query packing': 77,
                 'DSA index WMMA scores': 77,
                 'DSA index refinement key maximum': 77,
                 'DSA index refinement bounded threshold': 77,
                 'DSA index exact refinement': 77}
        phases = {'prefill': {'stages': [dict(name=k, calls=v) for k, v in names.items()]},
                  'decode': {'stages': []}}
        self.assertEqual(MODULE.category('index_refine_key_max(...)'),
                         'DSA index refinement key maximum')
        self.assertEqual(MODULE.category('index_refine_threshold_bound(...)'),
                         'DSA index refinement bounded threshold')
        self.assertEqual(MODULE.verify_index_wmma(phases, 8, True, True)['bound_key_max_calls'],
                         77)
        with self.assertRaises(AssertionError):
            MODULE.verify_index_wmma(phases, 8, True)
        phases['decode']['stages'].append(
            {'name': 'DSA index refinement bounded threshold', 'calls': 1})
        with self.assertRaises(AssertionError):
            MODULE.verify_index_wmma(phases, 8, True, True)

    def test_chunk_kda_requires_complete_prefill_only_sequence(self):
        names = ['prepare', 'gate_prefix', 'intra', 'kda_inter_off_kernel',
                 'inverse', 'transpose_state', 'kda_fused_h_o', 'finish', 'save_history']
        phases = {'prefill': {'kernels': [
            {'name': 'glm53_kda_chunk::' + name + '(...)',
             'calls': 272 * (2 if name == 'transpose_state' else 1)} for name in names]},
            'decode': {'kernels': []}}
        self.assertEqual(sum(MODULE.verify_chunk_kda(phases, 8).values()), 2720)
        self.assertEqual(MODULE.category(phases['prefill']['kernels'][0]['name']),
                         'Flash Kyojin chunk KDA')
        phases['decode']['kernels'].append(phases['prefill']['kernels'][0])
        with self.assertRaises(AssertionError):
            MODULE.verify_chunk_kda(phases, 8)
        phases['decode']['kernels'].clear()
        phases['prefill']['kernels'][-1]['calls'] -= 1
        with self.assertRaises(AssertionError):
            MODULE.verify_chunk_kda(phases, 8)
        phases['prefill']['kernels'][-1]['calls'] += 1
        phases['prefill']['kernels'].append({'name': 'glm53_rocm_kda_prefill_output(...)', 'calls': 1})
        with self.assertRaises(AssertionError):
            MODULE.verify_chunk_kda(phases, 8)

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

    def test_eight_full_chunks_require_sparse_dispatch_and_unchanged_decode(self):
        pp = {'Qwen Q8 MMQ': 154, 'GLM Q4_K MMQ': 544,
              'Original BF16 groups': 1050, 'Original F32 router groups': 336,
              'Qwen Q8 vectors': 8, 'Routed IQ2 paired F16': 336,
              'Routed Q2 scaled F16': 336, 'Qwen dense Q8 F16': 968,
              'Qwen dense Q8 I8': 2368, 'Flash dense KV expansion': 22,
              'DSA dense WMMA attention': 11, 'MHA weight expansion': 22,
              'MHA cache packing': 22, 'DSA sparse WMMA QK': 2464,
              'DSA sparse WMMA PV': 2464}
        tg = {'Qwen Q8 vectors': 440, 'GLM Q4_K vectors': 68,
              'Original BF16/F32 vectors': 176, 'Routed IQ2 vectors': 84,
              'Routed Q2 vectors': 42}
        phases = {name: {'stages': [{'name': k, 'calls': v} for k, v in values.items()]}
                  for name, values in [('prefill', pp), ('decode', tg)]}
        check = lambda: MODULE.verify_projection_inventory(
            phases, 'compact', 1, 'wmma', 'dense-mha-sparse', 8)
        self.assertEqual(check()['prefill'], 6458)
        self.assertEqual(check()['prefill_projection_kernel_calls'], 6122)
        hc = copy.deepcopy(phases)
        for stage in hc['decode']['stages']:
            if stage['name'] == 'Original BF16/F32 vectors':
                stage['calls'] = 86
        hc['decode']['stages'].append({'name': 'Flash BF16 mHC decode', 'calls': 90})
        hc_check = lambda: MODULE.verify_projection_inventory(
            hc, 'compact', 1, 'wmma', 'dense-mha-sparse', 8, True)
        self.assertEqual(hc_check()['decode_per_token'], 810)
        matrix = copy.deepcopy(hc)
        for stage in matrix['prefill']['stages']:
            if stage['name'] == 'Original BF16 groups':
                stage['name'] = 'Compensated BF16 matrix'
        matrix_check = lambda: MODULE.verify_projection_inventory(
            matrix, 'compact', 1, 'wmma', 'dense-mha-sparse', 8, True, True)
        self.assertEqual(matrix_check()['prefill'], 6458)
        self.assertEqual(MODULE.category('void glm53_bf16_matrix::project<32,32,1,2>(...)'),
                         'Compensated BF16 matrix')
        with self.assertRaises(AssertionError):
            MODULE.verify_projection_inventory(matrix, 'compact', 1, 'wmma', 'dense-mha-sparse', 8, True)
        matrix['decode']['stages'].append({'name': 'Compensated BF16 matrix', 'calls': 1})
        with self.assertRaises(AssertionError):
            matrix_check()
        matrix['decode']['stages'].pop()
        router = copy.deepcopy(matrix)
        for stage in router['prefill']['stages']:
            if stage['name'] == 'Original F32 router groups':
                stage['name'] = 'Compensated F32 router matrix'
        router_check = lambda: MODULE.verify_projection_inventory(
            router, 'compact', 1, 'wmma', 'dense-mha-sparse', 8, True, True, True)
        self.assertEqual(router_check()['prefill'], 6458)
        self.assertEqual(MODULE.category('void glm53_router_matrix::project<32,64,1,4>(...)'),
                         'Compensated F32 router matrix')
        with self.assertRaises(AssertionError):
            MODULE.verify_projection_inventory(router, 'compact', 1, 'wmma',
                                               'dense-mha-sparse', 8, True, True)
        router['decode']['stages'].append({'name': 'Compensated F32 router matrix', 'calls': 1})
        with self.assertRaises(AssertionError):
            router_check()
        router['decode']['stages'].pop()
        for stage in matrix['prefill']['stages']:
            if stage['name'] == 'Compensated BF16 matrix':
                stage['calls'] -= 1
        matrix['prefill']['stages'].append({'name': 'Original BF16 groups', 'calls': 1})
        with self.assertRaises(AssertionError):
            matrix_check()
        with self.assertRaises(AssertionError):
            MODULE.verify_projection_inventory(hc, 'compact', 1, 'wmma', 'dense-mha-sparse', 8)
        hc['prefill']['stages'].append({'name': 'Flash BF16 mHC decode', 'calls': 1})
        with self.assertRaises(AssertionError):
            hc_check()
        hc['prefill']['stages'].pop()
        hc['decode']['stages'][-1]['calls'] -= 1
        with self.assertRaises(AssertionError):
            hc_check()
        # One missing slice or one leaked old attention call cannot be hidden.
        phases['prefill']['stages'][-1]['calls'] -= 1
        with self.assertRaises(AssertionError):
            check()
        phases['prefill']['stages'][-1]['calls'] += 1
        phases['prefill']['stages'].append({'name': 'DSA attention', 'calls': 1})
        with self.assertRaises(AssertionError):
            check()
        phases['prefill']['stages'].pop()
        phases['decode']['stages'].append({'name': 'DSA sparse WMMA QK', 'calls': 1})
        with self.assertRaises(AssertionError):
            check()
        phases['decode']['stages'].pop()
        # The saved parent legitimately uses latent pairs on seven later chunks.
        for stage in phases['prefill']['stages']:
            if stage['name'].startswith('DSA sparse WMMA'):
                stage['calls'] = 0
        phases['prefill']['stages'].append({'name': 'DSA attention', 'calls': 77})
        self.assertEqual(MODULE.verify_projection_inventory(
            phases, 'compact', 1, 'wmma', 'dense-mha', 8)['prefill'], 6458)
        with self.assertRaises(AssertionError):
            check()

    def test_comparison_requires_identical_physical_input_and_contract(self):
        identity = {key: 0 for key in MODULE.CONTRACT_KEYS}
        identity.update(event='identity', prefill_chunk=2048, users=1, warmups=0,
                        repetitions=1, cache_policy='off', prefix_cache_bytes=0,
                        mode='ar', input_kind='physical-tokens')
        ids = list(range(2048))
        records = [identity, {'event': 'input', 'prompt_tokens': 2048,
            'physical_ids': ids,
            'physical_ids_sha256': hashlib.sha256(struct.pack('<2048i', *ids)).hexdigest()},
            {'event': 'job', 'prompt_tokens': 2048, 'prefill_tokens': 2048,
             'prefill_calls': 1, 'cached_tokens': 0, 'ssd_cached_tokens': 0},
            {'event': 'complete', 'exit_code': 0}]
        self.assertEqual(MODULE.verify_matched_contract(records, records, 2048)
                         ['physical_prompt_tokens'], 2048)
        for event, key, changed in [('identity', 'context_capacity', 32768),
                ('identity', 'dense_sampling', 'changed'),
                ('input', 'physical_ids', list(reversed(ids))),
                ('input', 'physical_ids_sha256', 'incorrect'),
                ('job', 'cached_tokens', 2048), ('job', 'prefill_calls', 2)]:
            other = copy.deepcopy(records)
            next(r for r in other if r['event'] == event)[key] = changed
            with self.subTest(event=event, key=key), self.assertRaises(AssertionError):
                MODULE.verify_matched_contract(records, other, 2048)
        with self.assertRaises(AssertionError):
            MODULE.verify_matched_contract(records, records, 2047)

    def test_compact_and_original_q4_categories(self):
        self.assertEqual(MODULE.category('glm53_qwen_latent::latent_qk_stats(...)'),
                         'DSA sparse WMMA QK')
        self.assertEqual(MODULE.category('glm53_qwen_latent::latent_pv(...)'),
                         'DSA sparse WMMA PV')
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
