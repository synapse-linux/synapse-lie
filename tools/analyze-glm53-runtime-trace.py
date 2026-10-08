#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline attribution of a single-block GLM lie-bench ROCm trace.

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


def digest(path):
    with path.open('rb') as source:
        value = hashlib.file_digest(source, 'sha256').hexdigest()
    return value


def category(name):
    if name.startswith('index_select('):
        return 'DSA serial selection'
    if 'glm53_index::partial_topk<' in name:
        return 'DSA parallel selection'
    if name.startswith('index_scores('):
        return 'DSA scalar scores'
    if name.startswith(('latent_attention(', 'latent_attention_pairs(')):
        return 'DSA attention'
    if 'glm53_qwen_mmq::mul_mat_q<' in name:
        quant = int(re.search(r'ggml_type\)(\d+)', name)[1])
        return {8: 'Qwen Q8 MMQ', 10: 'Routed Q2 MMQ',
                12: 'Qwen Q4 MMQ', 16: 'Routed IQ2 MMQ'}[quant]
    if 'glm53_qwen::mul_mat_vec_q_moe<' in name:
        quant = int(re.search(r'ggml_type\)(\d+)', name)[1])
        return {8: 'Qwen Q8 vectors', 12: 'Qwen Q4 vectors',
                16: 'Routed IQ2 vectors'}[quant]
    if 'glm53_qwen::Q2DownRowsKernel<' in name:
        return 'Routed Q2 vectors'
    if name.startswith('matrix_vector('):
        return 'Original BF16/F32 vectors'
    if name.startswith('bf16_group('):
        return 'Original BF16 groups'
    if name.startswith('void direct_group<8u>'):
        return 'Original Q8 K128 groups'
    if name.startswith('void direct_group<0u>'):
        return 'Original F32 router groups'
    if 'glm53_rocm_kda_' in name:
        return 'Flash KDA'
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


def analyze(directory, control, trace_prefix='glm53-trace', decode_selector='serial'):
    def csv_rows(suffix):
        with (directory / (trace_prefix + '_' + suffix + '.csv')).open(newline='') as source:
            return list(csv.DictReader(source))
    records = [json.loads(line) for line in (directory / 'bench.jsonl').read_text().splitlines()]
    jobs = [j for j in records if j.get('event') == 'job']
    assert len(jobs) == 1
    job = jobs[0]
    assert job['prefill_calls'] == 1 and job['prefill_tokens'] == job['prompt_tokens'] == 2048
    assert job['decode_calls'] == job['output_tokens'] == 128 and job['finish'] == 'length'
    rows = sorted(csv_rows('kernel_trace'), key=lambda row: int(row['Start_Timestamp']))
    batch = [row for row in rows if row['Kernel_Name'].startswith('batch_embeddings(')]
    decode = [row for row in rows if row['Kernel_Name'].startswith('embedding_vector(')]
    assert len(batch) == 1 and len(decode) == job['decode_calls']
    pp_start = int(batch[0]['Start_Timestamp'])
    tg_start = int(decode[0]['Start_Timestamp'])
    assert pp_start < tg_start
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
    calls = lambda p, c: sum(v['calls'] for v in phases[p]['stages'] if v['name'] == c)
    pp_projection = sum(calls('prefill', c) for c in [
        'Qwen Q8 MMQ', 'Qwen Q4 MMQ', 'Routed IQ2 MMQ', 'Routed Q2 MMQ',
        'Original BF16 groups', 'Original Q8 K128 groups',
        'Original F32 router groups', 'Qwen Q8 vectors'])
    tg_projection = sum(calls('decode', c) for c in [
        'Qwen Q8 vectors', 'Qwen Q4 vectors', 'Routed IQ2 vectors',
        'Routed Q2 vectors', 'Original BF16/F32 vectors'])
    assert pp_projection == 788 and tg_projection == 810 * 128
    assert calls('prefill', 'Original BF16 groups') == 112
    assert calls('prefill', 'Routed IQ2 MMQ') == 84
    assert calls('prefill', 'Routed Q2 MMQ') == 42
    verify_decode_selection(phases['decode']['stages'], decode_selector, 128)
    assert calls('decode', 'Original BF16/F32 vectors') == 176 * 128
    assert calls('decode', 'Routed IQ2 vectors') == 84 * 128
    assert calls('decode', 'Routed Q2 vectors') == 42 * 128
    api = csv_rows('hip_api_trace')
    api_summary = {}
    for key in ['setup', 'prefill', 'decode']:
        table = collections.defaultdict(lambda: {'calls': 0, 'duration_ns': 0})
        for row in api:
            if phase(int(row['Start_Timestamp'])) == key:
                table[row['Function']]['calls'] += 1
                table[row['Function']]['duration_ns'] += int(row['End_Timestamp']) - int(row['Start_Timestamp'])
        api_summary[key] = dict(table)
    original = [json.loads(line) for line in control.read_text().splitlines()]
    original_job = next(j for j in original if j.get('event') == 'job')
    output = job['output_ids']
    assert output == original_job['output_ids']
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
            'performance_qualification': False, 'numerical_code_changed': False,
            'decode_selector': decode_selector,
            'input_hashes': {name: digest(directory / name) for name in inputs},
            'control_sha256': digest(control), 'phases': phases, 'HIP_API': api_summary,
            'profiled_job': {k: v for k, v in job.items() if k != 'output_ids'},
            'unchanged_output_128_IDs': True, 'projection_invocations': {
                'prefill': pp_projection, 'decode_total': tg_projection,
                'decode_per_token': tg_projection // 128},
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
    args = parser.parse_args()
    result = analyze(args.directory, args.control, args.trace_prefix, args.decode_selector)
    with args.output.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    print(json.dumps({'exit_code': 0, 'projection_invocations': result['projection_invocations'],
                      'unchanged_output_128_IDs': result['unchanged_output_128_IDs'],
                      'output': str(args.output)}))


if __name__ == '__main__':
    main()
