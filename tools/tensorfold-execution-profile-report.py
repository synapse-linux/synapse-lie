# SPDX-License-Identifier: MIT
"""Read CUDA traces and saved output controls; never execute a model."""
from pathlib import Path
import argparse
import collections
import hashlib
import json
import sqlite3


def union_ns(intervals):
    total = 0
    left = right = None
    for start, end in sorted(intervals):
        if left is None:
            left, right = start, end
        elif start <= right:
            right = max(right, end)
        else:
            total += right - left
            left, right = start, end
    return total + (right - left if left is not None else 0)


def summarize(kernels, copies, memsets, runtime, start, end):
    selected = [row for row in kernels if start <= row['start'] and row['end'] <= end]
    selected_copies = [row for row in copies if start <= row['start'] and row['end'] <= end]
    selected_memsets = [row for row in memsets if start <= row['start'] and row['end'] <= end]
    totals = collections.defaultdict(lambda: {'calls': 0, 'total_ns': 0, 'max_ns': 0})
    for row in selected:
        value = totals[row['name']]
        duration = row['end'] - row['start']
        value['calls'] += 1
        value['total_ns'] += duration
        value['max_ns'] = max(value['max_ns'], duration)
    api = collections.defaultdict(lambda: {'calls': 0, 'total_ns': 0})
    for row in runtime:
        if start <= row['start'] and row['end'] <= end:
            value = api[row['name']]
            value['calls'] += 1
            value['total_ns'] += row['end'] - row['start']
    copy_totals = collections.defaultdict(lambda: {'calls': 0, 'bytes': 0, 'total_ns': 0})
    for row in selected_copies:
        value = copy_totals[str(row['copyKind'])]
        value['calls'] += 1
        value['bytes'] += row['bytes']
        value['total_ns'] += row['end'] - row['start']
    kernel_busy = union_ns((row['start'], row['end']) for row in selected)
    activities = selected + selected_copies + selected_memsets
    device_busy = union_ns((row['start'], row['end']) for row in activities)
    return {
        'start_ns': start, 'end_ns': end, 'wall_ns': end - start,
        'kernel_calls': len(selected), 'kernel_busy_ns': kernel_busy,
        'device_busy_ns': device_busy, 'device_uncovered_ns': end - start - device_busy,
        'uncovered_scope': 'No traced kernel/copy/memset in this interval; not an isolated host, I/O or reactive penalty',
        'kernel_totals': [dict(name=name, **value) for name, value in
                          sorted(totals.items(), key=lambda item: item[1]['total_ns'], reverse=True)],
        'copy_totals': dict(copy_totals), 'memset_calls': len(selected_memsets),
        'runtime_api_in_same_wall_window': [dict(name=name, **value) for name, value in
                                          sorted(api.items(), key=lambda item: item[1]['total_ns'], reverse=True)],
    }


def read_trace(path, backend, prompt, outputs):
    with sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True) as db:
        db.row_factory = sqlite3.Row
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        required = {'CUPTI_ACTIVITY_KIND_KERNEL', 'CUPTI_ACTIVITY_KIND_MEMCPY',
                    'CUPTI_ACTIVITY_KIND_RUNTIME', 'StringIds'}
        if not required.issubset(tables):
            raise RuntimeError('CUDA activity tables missing: ' + str(required - tables))
        kernels = [dict(row) for row in db.execute(
            'SELECT k.start,k.end,k.gridX,k.gridY,k.gridZ,k.globalPid,s.value name '
            'FROM CUPTI_ACTIVITY_KIND_KERNEL k JOIN StringIds s ON s.id=k.demangledName ORDER BY k.start')]
        copies = [dict(row) for row in db.execute('SELECT start,end,copyKind,bytes FROM CUPTI_ACTIVITY_KIND_MEMCPY ORDER BY start')]
        runtime = [dict(row) for row in db.execute(
            'SELECT r.start,r.end,s.value name FROM CUPTI_ACTIVITY_KIND_RUNTIME r '
            'JOIN StringIds s ON s.id=r.nameId ORDER BY r.start')]
        memsets = [dict(row) for row in db.execute('SELECT start,end FROM CUPTI_ACTIVITY_KIND_MEMSET ORDER BY start')] if 'CUPTI_ACTIVITY_KIND_MEMSET' in tables else []
    if len({row['globalPid'] for row in kernels}) != 1:
        raise RuntimeError('Expected one numerical GPU process per trace')
    if backend == 'native':
        embeds = [row for row in kernels if 'lie_cuda_embedding_args' in row['name']]
        row_axis, group_axis, groups = 'gridY', 'gridX', 20
    else:
        embeds = [row for row in kernels if row['name'] == '_embed' or row['name'].startswith('_embed_')]
        row_axis, group_axis, groups = 'gridX', 'gridY', 80
    if any(row[group_axis] != groups or row['gridZ'] != 1 for row in embeds):
        raise RuntimeError('Lookup geometry differs from the qualified 2560-column model')
    # Native lookup rows use gridY; original lookup rows use gridX.
    # Select the final complete physical prompt +255 autoregressive inputs;
    # startup synthetic warmups lie before this suffix and are excluded.
    needed = prompt + outputs - 1
    rows = 0
    selected = []
    for row in reversed(embeds):
        rows += row[row_axis]
        selected.append(row)
        if rows >= needed:
            break
    selected.reverse()
    if rows != needed or len(selected) <= outputs - 1:
        raise RuntimeError('Cannot identify a complete request embedding suffix: ' + backend)
    decode = selected[-(outputs - 1):]
    if any(row[row_axis] != 1 for row in decode):
        raise RuntimeError('Decode suffix is not 255 serial single-row inputs')
    prefill = selected[:-(outputs - 1)]
    if sum(row[row_axis] for row in prefill) != prompt:
        raise RuntimeError('Selected physical prompt differs')
    first = prefill[0]['start']
    boundary = decode[0]['start']
    # The trace contains one measured request after startup. Include its final
    # state/copy activity; this is not the consumer-visible inter-output timer.
    end = max(row['end'] for row in kernels + copies + memsets if row['start'] >= first)
    return {
        'cuda_process_identity': kernels[0]['globalPid'],
        'boundary_scope': 'Embedding-suffix selection; prefill-to-next-forward and decode-through-final-device-activity, including final state/copies. Not benchmark TTFT/TG.',
        'embedding_launches_before_request': len(embeds) - len(selected),
        'embedding_token_rows_axis': row_axis,
        'prompt_embedding_launches': len(prefill),
        'physical_prompt_rows': sum(row[row_axis] for row in prefill),
        'decode_embedding_launches': len(decode),
        'prefill': summarize(kernels, copies, memsets, runtime, first, boundary),
        'decode': summarize(kernels, copies, memsets, runtime, boundary, end),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--attempt', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    attempt = args.attempt.resolve(strict=True)
    receipt = json.loads((attempt / 'result.json').read_text())
    if receipt['exit_code'] or not receipt['all_full_ids_equal'] or not receipt['all_profiled_ids_equal_uninstrumented_control']:
        raise RuntimeError('Matched instrumented outputs are not qualified')
    prompt, outputs = receipt['physical_prompt_tokens'], receipt['output_tokens']
    report = {
        'schema': 'synapse-lie.tensorfold-execution-profile.v1',
        'scope': 'CUDA execution diagnostics only; no uninstrumented throughput or causal reactive gain claim',
        'receipt_sha256': hashlib.sha256((attempt / 'result.json').read_bytes()).hexdigest(),
        'physical_prompt_tokens': prompt, 'output_tokens': outputs,
        'all_profiled_ids_equal_uninstrumented_control': True,
        'original_execution': receipt['original_execution'], 'arms': {},
    }
    for backend in ('native', 'original-v061'):
        path = attempt / backend / 'cuda-trace.sqlite'
        expected = next(row['sha256'] for row in receipt['traces']
                        if Path(row['path']).parts[-3:] == (attempt.name, backend, 'cuda-trace.sqlite'))
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError('Trace changed: ' + backend)
        report['arms'][backend] = dict(sqlite_sha256=actual, **read_trace(path, backend, prompt, outputs))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'exit_code': 0, 'physical_prompt_tokens': prompt,
                     'phases': {backend: {phase: {key: values[phase][key] for key in
                                ('wall_ns', 'kernel_calls', 'kernel_busy_ns', 'device_uncovered_ns')}
                                for phase in ('prefill', 'decode')}
                                for backend, values in report['arms'].items()}}))


if __name__ == '__main__':
    main()
