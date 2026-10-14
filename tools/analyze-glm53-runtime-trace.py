#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline attribution of full-2048-chunk GLM lie-bench ROCm traces.

Never opens a device/model or runs inference. Raw input order is unspecified;
sort timestamp intervals, preserve overlaps, and cross-check independent SDK
statistics. Profiled durations are attribution, not performance qualification.
"""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics
import struct


def digest(path):
    with path.open('rb') as source:
        value = hashlib.file_digest(source, 'sha256').hexdigest()
    return value


def category(name):
    if name.startswith('glm53_qwen_latent::narrow_scaled_query('):
        return 'DSA sparse query packing'
    if name.startswith('glm53_qwen_latent::latent_qk_stats('):
        return 'DSA sparse WMMA QK'
    if name.startswith('glm53_qwen_latent::latent_pv('):
        return 'DSA sparse WMMA PV'
    if 'glm53_qwen_mha::MhaProjectionKernel<' in name:
        return 'Flash dense KV expansion'
    if 'glm53_qwen_mha::FlashDenseAttentionKernel<' in name:
        return 'DSA dense WMMA attention'
    if 'glm53_qwen_mha::expand_' in name:
        return 'MHA weight expansion'
    if 'glm53_qwen_mha::narrow_kv(' in name:
        return 'MHA cache packing'
    if 'glm53_qwen_dense::DenseF16GEMMKernel<' in name:
        return 'Qwen dense Q8 F16'
    if 'glm53_qwen_dense::W8A8BlockedWmmaGEMMKernel<' in name:
        return 'Qwen dense Q8 I8'
    if name.startswith(('glm53_qwen_dense::narrow(',
                        'glm53_qwen_dense::QuantizeQ8Tiled')):
        return 'Activation packing'
    if name.startswith('index_select('):
        return 'DSA serial selection'
    if 'glm53_index::partial_topk<' in name:
        return 'DSA parallel selection'
    if name.startswith('index_scores('):
        return 'DSA scalar scores'
    if name.startswith('index_scores_prefill('):
        return 'DSA prefill scores'
    if name.startswith('index_pack_query_halves('):
        return 'DSA index F32 query packing'
    if name.startswith('index_scores_wmma16('):
        return 'DSA index WMMA scores'
    if name.startswith('index_refine_threshold('):
        return 'DSA index refinement threshold'
    if name.startswith(('index_refine_key_max(',
                        'index_refine_key_max_parts(',
                        'index_refine_key_max_merge(')):
        return 'DSA index refinement key maximum'
    if name.startswith('index_refine_threshold_bound('):
        return 'DSA index refinement bounded threshold'
    if name.startswith('index_refine_scores('):
        return 'DSA index exact refinement'
    if name.startswith(('latent_attention(', 'latent_attention_pairs(')):
        return 'DSA attention'
    if 'glm53_qwen_routed::RoutedF16GEMMKernel<' in name:
        quant = int(re.search(r'WeightType\)(\d+)', name)[1])
        return {16: 'Routed IQ2 paired F16', 10: 'Routed Q2 scaled F16'}[quant]
    if name.startswith(('glm53_qwen_routed::compact_bounds(',
                        'glm53_qwen_routed::compact_rows(')):
        return 'Expert routing'
    if name.startswith(('glm53_qwen_routed::narrow(',
                        'glm53_qwen_routed::PackQ2ScaledRowsKernel(')):
        return 'Activation packing'
    if 'glm53_qwen_mmq::mul_mat_q<' in name:
        quant = int(re.search(r'ggml_type\)(\d+)', name)[1])
        return {8: 'Qwen Q8 MMQ', 10: 'Routed Q2 MMQ',
                12: 'GLM Q4_K MMQ', 16: 'Routed IQ2 MMQ'}[quant]
    if 'glm53_qwen::mul_mat_vec_q_moe<' in name:
        quant = int(re.search(r'ggml_type\)(\d+)', name)[1])
        return {8: 'Qwen Q8 vectors', 12: 'GLM Q4_K vectors',
                16: 'Routed IQ2 vectors'}[quant]
    if 'glm53_qwen::Q2DownRowsKernel<' in name:
        return 'Routed Q2 vectors'
    if name.startswith('matrix_vector('):
        return 'Original BF16/F32 vectors'
    if name.startswith('hc_decode_bf16('):
        return 'Flash BF16 mHC decode'
    if name.startswith('bf16_group('):
        return 'Original BF16 groups'
    if 'glm53_bf16_matrix::project<' in name:
        return 'Compensated BF16 matrix'
    if 'glm53_router_matrix::project<' in name:
        return 'Compensated F32 router matrix'
    if name.startswith('void direct_group<8u>'):
        return 'Original Q8 K128 groups'
    if name.startswith('void direct_group<0u>'):
        return 'Original F32 router groups'
    if 'glm53_rocm_kda_' in name:
        return 'Flash KDA'
    if 'glm53_kda_chunk::' in name:
        return 'Flash Kyojin chunk KDA'
    if 'quantize_' in name:
        return 'Activation packing'
    if name.startswith(('hc_', 'rms_vector(')):
        return 'mHC and normalization'
    if 'mm_ids_' in name or name.startswith(('route_', 'decode_safe_routes(')):
        return 'Expert routing'
    if name.startswith('swiglu_') or name.startswith('experts_combine('):
        return 'Activation and expert combination'
    if name.startswith('__amd_rocclr_'):
        return 'Runtime fill/copy kernels'
    return 'Other'


def summarize(rows):
    if not rows:
        return {'calls': 0, 'kernel_sum_ns': 0, 'busy_union_ns': 0,
                'span_ns': 0, 'gap_ns': 0, 'stages': [], 'kernels': []}
    grouped = collections.defaultdict(list)
    stages = collections.defaultdict(lambda: {'calls': 0, 'duration_ns': 0})
    intervals = []
    grids = collections.defaultdict(set)
    for row in rows:
        name = row['Kernel_Name']
        start, end = int(row['Start_Timestamp']), int(row['End_Timestamp'])
        assert 0 <= start <= end
        duration = end - start
        grouped[name].append(duration)
        stages[category(name)]['calls'] += 1
        stages[category(name)]['duration_ns'] += duration
        intervals.append((start, end))
        grid = tuple(int(row['Grid_Size_' + axis]) for axis in 'XYZ')
        block = tuple(int(row['Workgroup_Size_' + axis]) for axis in 'XYZ')
        assert all(g > 0 and b > 0 and g % b == 0 for g, b in zip(grid, block))
        grids[name].add((grid, block, tuple(g // b for g, b in zip(grid, block)),
                         int(row['Scratch_Size']), int(row['VGPR_Count'])))
    intervals.sort()
    begin, last = intervals[0]
    busy = 0
    for start, end in intervals[1:]:
        if start > last:
            busy += last - begin
            begin, last = start, end
        else:
            last = max(last, end)
    busy += last - begin
    span = max(e for _, e in intervals) - intervals[0][0]
    total = sum(sum(values) for values in grouped.values())
    kernels = []
    for name, values in sorted(grouped.items(), key=lambda pair: -sum(pair[1])):
        median = statistics.median(values)
        kernels.append({'name': name, 'category': category(name), 'calls': len(values),
                        'duration_ns': sum(values), 'median_ns': median,
                        'min_ns': min(values), 'max_ns': max(values),
                        'over_10x_median': sum(v > 10 * median for v in values),
                        'resources': [{'grid_workitems': g, 'workgroup': b,
                                       'grid_workgroups': c, 'scratch_bytes': s,
                                       'VGPR_count': v}
                                      for g, b, c, s, v in sorted(grids[name])]})
    return {'calls': len(rows), 'kernel_sum_ns': total, 'busy_union_ns': busy,
            'span_ns': span, 'gap_ns': span - busy,
            'overlap_sum_minus_union_ns': total - busy,
            'stages': [{'name': name, **v, 'kernel_sum_percent': 100 * v['duration_ns'] / total}
                       for name, v in sorted(stages.items(), key=lambda pair: -pair[1]['duration_ns'])],
            'kernels': kernels}


def verify_decode_selection(stages, selector, tokens):
    assert selector in ('serial', 'parallel')
    calls = lambda name: sum(s['calls'] for s in stages if s['name'] == name)
    assert calls('DSA scalar scores') == 11 * tokens
    assert calls('DSA ' + selector + ' selection') == 11 * tokens
    other = 'parallel' if selector == 'serial' else 'serial'
    assert calls('DSA ' + other + ' selection') == 0


def verify_index_wmma(phases, prefill_chunks, refinement=False, bound=False):
    """Require every sparse layer to use the new score and pack path only."""
    assert prefill_chunks >= 2
    assert not bound or refinement
    calls = lambda phase, name: sum(s['calls'] for s in phases[phase]['stages']
                                    if s['name'] == name)
    expected = 11 * (prefill_chunks - 1)
    assert calls('prefill', 'DSA index F32 query packing') == expected
    assert calls('prefill', 'DSA index WMMA scores') == expected
    assert calls('prefill', 'DSA prefill scores') == 0
    for name, enabled in (
        ('DSA index refinement threshold', refinement and not bound),
        ('DSA index refinement key maximum', bound),
        ('DSA index refinement bounded threshold', bound),
        ('DSA index exact refinement', refinement),
    ):
        assert calls('prefill', name) == (expected if enabled else 0)
        assert calls('decode', name) == 0
    for name in ('DSA index F32 query packing', 'DSA index WMMA scores'):
        assert calls('decode', name) == 0
    return {'query_pack_calls': expected, 'matrix_score_calls': expected,
            'refinement_calls': expected if refinement else 0,
            'bound_key_max_calls': expected if bound else 0,
            'scalar_prefill_score_calls': 0}


def verify_projection_inventory(phases, expert_prefill, tokens, dense_prefill='mmq',
                                attention_prefill='latent', prefill_chunks=1, hc_decode=False,
                                bf16_matrix=False, router_matrix=False):
    assert expert_prefill in ('mmq', 'compact') and tokens > 0
    assert dense_prefill in ('mmq', 'wmma')
    assert attention_prefill in ('latent', 'dense-mha', 'dense-mha-sparse')
    assert isinstance(prefill_chunks, int) and 1 <= prefill_chunks <= 512
    mha = attention_prefill != 'latent'
    sparse = attention_prefill == 'dense-mha-sparse'
    later = prefill_chunks - 1
    assert not mha or dense_prefill == 'wmma'
    calls = lambda p, c: sum(v['calls'] for v in phases[p]['stages'] if v['name'] == c)
    projection_kernels = sum(calls('prefill', c) for c in [
        'Qwen Q8 MMQ', 'GLM Q4_K MMQ', 'Routed IQ2 MMQ', 'Routed Q2 MMQ',
        'Routed IQ2 paired F16', 'Routed Q2 scaled F16',
        'Original BF16 groups', 'Compensated BF16 matrix', 'Original Q8 K128 groups',
        'Original F32 router groups', 'Compensated F32 router matrix', 'Qwen Q8 vectors',
        'Qwen dense Q8 F16', 'Qwen dense Q8 I8', 'Flash dense KV expansion'])
    # One paired kernel performs two original logical projections.
    pp_projection = projection_kernels + calls('prefill', 'Routed IQ2 paired F16')
    tg_projection = sum(calls('decode', c) for c in [
        'Qwen Q8 vectors', 'GLM Q4_K vectors', 'Routed IQ2 vectors',
        'Routed Q2 vectors', 'Original BF16/F32 vectors', 'Flash BF16 mHC decode'])
    assert pp_projection == 788 + 810 * later and tg_projection == 810 * tokens
    q8_per_chunk = 22 if dense_prefill == 'wmma' else 371
    assert calls('prefill', 'Qwen Q8 MMQ') == q8_per_chunk * prefill_chunks - (22 if mha else 0)
    assert calls('prefill', 'Flash dense KV expansion') == (22 if mha else 0)
    assert calls('prefill', 'DSA dense WMMA attention') == (11 if mha else 0)
    assert calls('prefill', 'MHA weight expansion') == (22 if mha else 0)
    assert calls('prefill', 'MHA cache packing') == (22 if mha else 0)
    if mha:
        assert calls('prefill', 'DSA attention') == (0 if sparse else 11 * later)
    for name in ('DSA sparse WMMA QK', 'DSA sparse WMMA PV'):
        assert calls('prefill', name) == (11 * later * 32 if sparse else 0)
        assert calls('decode', name) == 0
    for c in ('Flash dense KV expansion', 'DSA dense WMMA attention',
              'MHA weight expansion', 'MHA cache packing'):
        assert calls('decode', c) == 0
    assert calls('prefill', 'Original Q8 K128 groups') == (0 if dense_prefill == 'wmma' else 68 * prefill_chunks)
    assert calls('prefill', 'Qwen dense Q8 F16') == (121 * prefill_chunks if dense_prefill == 'wmma' else 0)
    assert calls('prefill', 'Qwen dense Q8 I8') == (296 * prefill_chunks if dense_prefill == 'wmma' else 0)
    assert calls('prefill', 'Qwen Q8 vectors') == prefill_chunks
    assert calls('decode', 'Qwen dense Q8 F16') == calls('decode', 'Qwen dense Q8 I8') == 0
    assert calls('prefill', 'Original BF16 groups') == (0 if bf16_matrix else 112 + 134 * later)
    assert calls('prefill', 'Compensated BF16 matrix') == (112 + 134 * later if bf16_matrix else 0)
    assert calls('decode', 'Compensated BF16 matrix') == 0
    assert calls('prefill', 'GLM Q4_K MMQ') == 68 * prefill_chunks
    assert calls('prefill', 'Original F32 router groups') == (0 if router_matrix else 42 * prefill_chunks)
    assert calls('prefill', 'Compensated F32 router matrix') == (42 * prefill_chunks if router_matrix else 0)
    assert calls('decode', 'Compensated F32 router matrix') == 0
    assert calls('prefill', 'Routed IQ2 MMQ') == (84 * prefill_chunks if expert_prefill == 'mmq' else 0)
    assert calls('prefill', 'Routed Q2 MMQ') == (42 * prefill_chunks if expert_prefill == 'mmq' else 0)
    assert calls('prefill', 'Routed IQ2 paired F16') == (42 * prefill_chunks if expert_prefill == 'compact' else 0)
    assert calls('prefill', 'Routed Q2 scaled F16') == (42 * prefill_chunks if expert_prefill == 'compact' else 0)
    assert calls('decode', 'Qwen Q8 vectors') == 440 * tokens
    assert calls('decode', 'GLM Q4_K vectors') == 68 * tokens
    assert calls('decode', 'Original BF16/F32 vectors') == (86 if hc_decode else 176) * tokens
    assert calls('decode', 'Flash BF16 mHC decode') == (90 if hc_decode else 0) * tokens
    assert calls('prefill', 'Flash BF16 mHC decode') == 0
    assert calls('decode', 'Routed IQ2 vectors') == 84 * tokens
    assert calls('decode', 'Routed Q2 vectors') == 42 * tokens
    return {'prefill': pp_projection, 'prefill_chunks': prefill_chunks,
            'prefill_projection_kernel_calls': projection_kernels,
            'decode_total': tg_projection, 'decode_per_token': tg_projection // tokens}


CONTRACT_KEYS = ('suite', 'execution', 'mode', 'vision_model', 'mtp_model',
    'mtp_draft_tokens_requested', 'dense_sampling', 'synthetic', 'cache_policy',
    'prefix_cache_bytes', 'ssd_quota_bytes', 'ssd_staging_bytes', 'context_capacity',
    'prefill_chunk', 'users', 'output_limit', 'warmups', 'repetitions', 'input_kind')


def verify_matched_contract(candidate, control, prompt_tokens):
    """Require the physical input and benchmark contract, not just equal lengths."""
    assert 0 < prompt_tokens <= 1048576 and prompt_tokens % 2048 == 0
    def one(records, event):
        rows = [r for r in records if r.get('event') == event]
        assert len(rows) == 1, event
        return rows[0]
    a, b = one(candidate, 'identity'), one(control, 'identity')
    for key in CONTRACT_KEYS:
        assert a[key] == b[key], ('Different benchmark contract', key)
    assert a['prefill_chunk'] == 2048 and a['users'] == 1
    assert a['warmups'] == 0 and a['repetitions'] == 1
    assert a['cache_policy'] == 'off' and a['prefix_cache_bytes'] == 0
    assert a['mode'] == 'ar' and a['input_kind'] == 'physical-tokens'
    inputs = [one(records, 'input') for records in (candidate, control)]
    assert inputs[0]['physical_ids'] == inputs[1]['physical_ids'], 'Different input IDs'
    for value in inputs:
        ids = value['physical_ids']
        assert value['prompt_tokens'] == len(ids) == prompt_tokens
        actual = hashlib.sha256(struct.pack('<' + 'i' * len(ids), *ids)).hexdigest()
        assert actual == value['physical_ids_sha256'], 'Input digest mismatch'
    for records in (candidate, control):
        job = one(records, 'job')
        assert job['prefill_tokens'] == job['prompt_tokens'] == prompt_tokens
        assert job['prefill_calls'] == prompt_tokens // 2048
        assert job['cached_tokens'] == job['ssd_cached_tokens'] == 0
        assert one(records, 'complete')['exit_code'] == 0
    return {key: a[key] for key in CONTRACT_KEYS} | {
        'physical_prompt_tokens': prompt_tokens,
        'physical_ids_sha256': inputs[0]['physical_ids_sha256']}


def compare_output(candidate, control):
    actual, expected = candidate['output_ids'], control['output_ids']
    matched = 0
    for a, b in zip(actual, expected):
        if a != b:
            break
        matched += 1
    same_ids = actual == expected
    return {'exact_IDs': same_ids, 'matched_prefix_tokens': matched,
            'first_difference_index': None if same_ids else matched,
            'candidate_ID_at_difference': actual[matched] if matched < len(actual) else None,
            'control_ID_at_difference': expected[matched] if matched < len(expected) else None,
            'candidate_tokens': len(actual), 'control_tokens': len(expected),
            'same_token_count': len(actual) == len(expected),
            'same_finish': candidate['finish'] == control['finish'],
            'independent_quality_qualification': False}


def verify_chunk_kda(phases, chunks):
    """Require every preparation/state stage and no chunk work in decode."""
    names = {'prepare': 1, 'gate_prefix': 1, 'intra': 1, 'kda_inter_off_kernel': 1,
             'inverse': 1, 'transpose_state': 2, 'kda_fused_h_o': 1, 'finish': 1,
             'save_history': 1}
    seen = {}
    for phase in ('prefill', 'decode'):
        for row in phases[phase]['kernels']:
            name = row['name']
            if 'glm53_kda_chunk::' in name:
                assert phase == 'prefill'
                function = name.split('glm53_kda_chunk::', 1)[1].split('(', 1)[0]
                assert function in names and function not in seen
                seen[function] = row['calls']
            if phase == 'prefill':
                assert 'glm53_rocm_kda_' not in name
    assert seen == {k: v * 34 * chunks for k, v in names.items()}
    return seen


def analyze(directory, control, trace_prefix='glm53-trace', decode_selector='serial',
            expert_prefill='mmq', dense_prefill='mmq', attention_prefill='latent',
            prompt_tokens=2048, hc_decode=False, kda_chunk=False, bf16_matrix=False,
            router_matrix=False, index_wmma=False, index_refine=False,
            index_refine_bound=False):
    def csv_rows(suffix):
        with (directory / (trace_prefix + '_' + suffix + '.csv')).open(newline='') as source:
            return list(csv.DictReader(source))
    records = [json.loads(line) for line in (directory / 'bench.jsonl').read_text().splitlines()]
    jobs = [j for j in records if j.get('event') == 'job']
    assert len(jobs) == 1
    job = jobs[0]
    original = [json.loads(line) for line in control.read_text().splitlines()]
    contract = verify_matched_contract(records, original, prompt_tokens)
    chunks = prompt_tokens // 2048
    assert 0 < job['decode_calls'] == job['output_tokens'] <= 128
    if expert_prefill == 'mmq' and dense_prefill == 'mmq':
        assert job['output_tokens'] == 128 and job['finish'] == 'length'
    tokens = job['decode_calls']
    assert len(job['output_ids']) == tokens
    rows = sorted(csv_rows('kernel_trace'), key=lambda row: int(row['Start_Timestamp']))
    batch = [row for row in rows if row['Kernel_Name'].startswith('batch_embeddings(')]
    decode = [row for row in rows if row['Kernel_Name'].startswith('embedding_vector(')]
    assert len(batch) == chunks and len(decode) == job['decode_calls']
    pp_start = int(batch[0]['Start_Timestamp'])
    tg_start = int(decode[0]['Start_Timestamp'])
    assert pp_start < tg_start
    starts = [int(row['Start_Timestamp']) for row in batch]
    assert all(a < b for a, b in zip(starts, starts[1:] + [tg_start]))
    phase = lambda ts: 'setup' if ts < pp_start else 'prefill' if ts < tg_start else 'decode'
    by_phase = collections.defaultdict(list)
    observed = collections.defaultdict(lambda: [0, 0])
    for row in rows:
        by_phase[phase(int(row['Start_Timestamp']))].append(row)
        v = observed[row['Kernel_Name']]
        v[0] += 1
        v[1] += int(row['End_Timestamp']) - int(row['Start_Timestamp'])
    independent_stats = csv_rows('kernel_stats')
    assert len(independent_stats) == len(observed)
    for row in independent_stats:
        assert observed[row['Name']] == [int(row['Calls']), int(row['TotalDurationNs'])]
    phases = {key: summarize(by_phase[key]) for key in ['setup', 'prefill', 'decode']}
    chunk_kda_invocations = verify_chunk_kda(phases, chunks) if kda_chunk else None
    assert not index_refine or index_wmma
    assert not index_refine_bound or index_refine
    index_wmma_invocations = verify_index_wmma(
        phases, chunks, index_refine, index_refine_bound) if index_wmma else None
    projections = verify_projection_inventory(phases, expert_prefill, tokens, dense_prefill,
                                               attention_prefill, chunks, hc_decode, bf16_matrix, router_matrix)
    chunk_stats = []
    for index, (start, end) in enumerate(zip(starts, starts[1:] + [tg_start])):
        chunk_stats.append({'position': index * 2048, 'tokens': 2048,
            **summarize([row for row in by_phase['prefill']
                         if start <= int(row['Start_Timestamp']) < end])})
    verify_decode_selection(phases['decode']['stages'], decode_selector, tokens)
    api = csv_rows('hip_api_trace')
    api_summary = {}
    for key in ['setup', 'prefill', 'decode']:
        table = collections.defaultdict(lambda: {'calls': 0, 'duration_ns': 0})
        for row in api:
            if phase(int(row['Start_Timestamp'])) == key:
                table[row['Function']]['calls'] += 1
                table[row['Function']]['duration_ns'] += int(row['End_Timestamp']) - int(row['Start_Timestamp'])
        api_summary[key] = dict(table)
    original_job = next(j for j in original if j.get('event') == 'job')
    comparison = compare_output(job, original_job)
    if expert_prefill == 'mmq' and dense_prefill == 'mmq':
        assert comparison['exact_IDs']
    inputs = ['bench.jsonl', trace_prefix + '_kernel_trace.csv', trace_prefix + '_kernel_stats.csv',
              trace_prefix + '_hip_api_trace.csv', trace_prefix + '_memory_copy_trace.csv',
              trace_prefix + '_memory_allocation_trace.csv', 'command.json',
              'collection.json', 'release.json', 'strong-closure.json']
    command = json.loads((directory / 'command.json').read_text())
    assert command['exit_code'] == 0 and command['guard_reason'] is None
    closure = json.loads((directory / 'strong-closure.json').read_text())
    assert closure['artifacts_verified'] and closure['actual_gpu_exit_code'] == 0
    collection = json.loads((directory / 'collection.json').read_text())
    for name, value in collection['artifacts'].items():
        assert digest(directory / name) == value
    return {'schema': 'synapse-lie.glm53-runtime-attribution.v1', 'host': '192.168.5.155',
            'performance_qualification': False,
            'numerical_code_changed': expert_prefill == 'compact' or dense_prefill == 'wmma' or index_wmma,
            'decode_selector': decode_selector, 'expert_prefill': expert_prefill,
            'dense_prefill': dense_prefill,
            'attention_prefill': attention_prefill,
            'hc_decode': hc_decode,
            'kda_chunk': kda_chunk, 'chunk_kda_invocations': chunk_kda_invocations,
            'index_wmma': index_wmma, 'index_refine': index_refine,
            'index_refine_bound': index_refine_bound,
            'index_wmma_invocations': index_wmma_invocations,
            'bf16_matrix': bf16_matrix,
            'router_matrix': router_matrix,
            'matched_contract': contract,
            'comparison_is_self_reference': (directory / 'bench.jsonl').resolve() == control.resolve(),
            'input_hashes': {name: digest(directory / name) for name in inputs},
            'control_sha256': digest(control), 'phases': phases, 'HIP_API': api_summary,
            'prefill_chunks': chunk_stats,
            'profiled_job': {k: v for k, v in job.items() if k != 'output_ids'},
            'unchanged_output_128_IDs': comparison['exact_IDs'] and tokens == 128,
            'output_comparison': comparison, 'projection_invocations': projections,
            'phase_boundary': {'prefill_start_ns': pp_start, 'decode_start_ns': tg_start,
                'method': 'Sorted GPU timestamps at batch_embeddings and first embedding_vector',
                'limitation': 'Frontier copies immediately before embedding belong to the preceding interval; no kernel attribution implies CPU time.'},
            'limitations': ['One instrumented diagnostic, not a .157 rate or model comparison.',
                'Kernel names/counts confirm branch execution, not all weight-offset identities or broad quality.',
                'GPU gaps are not isolated CPU scheduling costs; API waits overlap GPU execution.',
                'The earlier unprofiled cold-admission gap has no saved API attribution.']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--control', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--trace-prefix', default='glm53-trace')
    parser.add_argument('--decode-selector', choices=['serial', 'parallel'], default='serial')
    parser.add_argument('--expert-prefill', choices=['mmq', 'compact'], default='mmq')
    parser.add_argument('--dense-prefill', choices=['mmq', 'wmma'], default='mmq')
    parser.add_argument('--attention-prefill', choices=['latent', 'dense-mha', 'dense-mha-sparse'], default='latent')
    parser.add_argument('--prompt-tokens', type=int, default=2048)
    parser.add_argument('--hc-decode', action='store_true')
    parser.add_argument('--kda-chunk', action='store_true')
    parser.add_argument('--bf16-matrix', action='store_true')
    parser.add_argument('--router-matrix', action='store_true')
    parser.add_argument('--index-wmma', action='store_true')
    parser.add_argument('--index-refine', action='store_true')
    parser.add_argument('--index-refine-bound', action='store_true')
    args = parser.parse_args()
    result = analyze(args.directory, args.control, args.trace_prefix, args.decode_selector,
                     args.expert_prefill, args.dense_prefill, args.attention_prefill,
                     args.prompt_tokens, args.hc_decode, args.kda_chunk, args.bf16_matrix,
                     args.router_matrix, args.index_wmma, args.index_refine,
                     args.index_refine_bound)
    with args.output.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps({'exit_code': 0, 'projection_invocations': result['projection_invocations'],
                      'unchanged_output_128_IDs': result['unchanged_output_128_IDs'],
                      'output': str(args.output)}))


if __name__ == '__main__':
    main()
