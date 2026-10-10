#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Export original TensorFold HTTP qualification data, preserving workload scope."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics


def load(path, require_complete=True):
    path = Path(path)
    result = json.loads((path / 'result.json').read_text())
    qualifier = json.loads((path / 'qualification.json').read_text())
    runner = json.loads((path / 'baseline/result.json').read_text())
    rows = [json.loads(line) for line in (path / 'requests.jsonl').read_text().splitlines()]
    complete = all(r.get('exit_code') == 0 for r in (result, qualifier, runner))
    if require_complete and not complete:
        raise ValueError(f'Incomplete qualification: {path}')
    if not all(result.get(k) for k in ('reference_stopped', 'reference_configuration_preserved', 'gpu_free')):
        raise ValueError(f'Missing retirement proof: {path}')
    for row in rows:
        if not row.get('ok'):
            raise ValueError(f'Failed completed request: {row.get("name")}')
        for key in ('prompt_tokens', 'completion_tokens', 'cached'):
            if type(row.get(key)) is not int or row[key] < 0:
                raise ValueError(f'Invalid count: {key}')
        if row['cached'] > row['prompt_tokens']:
            raise ValueError('Prefix hits exceed physical prompt')
        for key in ('prefill_s', 'decode_s', 'ttft', 'elapsed'):
            if not isinstance(row.get(key), (int, float)) or not math.isfinite(row[key]) or row[key] < 0:
                raise ValueError(f'Invalid time: {key}')
        if not row['decode_s'] or not row['completion_tokens']:
            raise ValueError('Missing decode observation')
        if not isinstance(row.get('token_ids'), list) or len(row['token_ids']) != row['completion_tokens']:
            raise ValueError('Returned token IDs do not match actual completion count')
        row['decode_tps'] = row['completion_tokens'] / row['decode_s']
        row['new_prompt_tokens'] = row['prompt_tokens'] - row['cached']
        row['prefill_tps'] = row['new_prompt_tokens'] / row['prefill_s'] if row['prefill_s'] else None
        row['reasoning_tokens'] = (row.get('completion_tokens_details') or {}).get('reasoning_tokens')
        row['visible_content_present'] = bool(row.get('content'))
    return {'path': str(path.resolve()), 'complete': complete, 'result': result,
            'qualification': qualifier, 'runner': {k: runner[k] for k in
            ('exit_code', 'container_exit_code', 'errors', 'image', 'thermal_profile')},
            'requests_sha256': hashlib.sha256((path / 'requests.jsonl').read_bytes()).hexdigest(),
            'rows': rows}


def distribution(values):
    values = [v for v in values if v is not None]
    return {'median': statistics.median(values), 'min': min(values), 'max': max(values), 'all': values} if values else None


def summarize(data):
    groups = {}
    for row in data['rows']:
        if row['stage'] == 'warmup' or row['stage'].startswith('parity-'):
            continue
        key = (row['stage'], row['clients'], row.get('requested_prose_size'))
        groups.setdefault(key, []).append(row)
    entries = []
    for (stage, clients, context), rows in sorted(groups.items()):
        trials = {}
        for row in rows:
            trials.setdefault(row.get('trial'), []).append(row)
        aggregate = []
        if all(r.get('group_wall_s') for r in rows):
            for trial in trials.values():
                if len(trial) != clients or len({r['group_wall_s'] for r in trial}) != 1:
                    raise ValueError('Incomplete or inconsistent concurrent group')
                aggregate.append(sum(r['completion_tokens'] for r in trial) / trial[0]['group_wall_s'])
        entry = {'stage': stage, 'clients': clients, 'context': context,
                 'requests': len(rows), 'trials': len(trials), 'names': [r['name'] for r in rows],
                 'visible_content_requests': sum(r['visible_content_present'] for r in rows),
                 'finish_reasons': sorted({r['finish_reason'] for r in rows})}
        for key in ('prompt_tokens', 'cached', 'completion_tokens', 'reasoning_tokens', 'prefill_s',
                    'prefill_tps', 'decode_s', 'decode_tps', 'ttft', 'answer_ttft', 'elapsed'):
            entry[key] = distribution([r.get(key) for r in rows])
        entry['aggregate_http_tps'] = distribution(aggregate)
        drafted = sum(r.get('drafted', 0) for r in rows)
        accepted = sum(r.get('accepted', 0) for r in rows)
        entry['drafted'], entry['accepted'] = drafted, accepted
        entry['acceptance'] = accepted / drafted if drafted else None
        entries.append(entry)
    return entries


def telemetry(path):
    rows = [json.loads(line) for line in (Path(path) / 'baseline/observations.jsonl').read_text().splitlines()]
    margins = [r['gpu_thermal_margin_c'] for r in rows if r.get('gpu_thermal_margin_c') is not None]
    gpu = [r['gpu_c'] for r in rows if r.get('gpu_c') is not None]
    acpi = [t['value_c'] for r in rows for t in r.get('temperatures', []) if t['name'] == 'acpitz']
    fans = [r['fan']['level'] for r in rows if r.get('fan')]
    return {'samples': len(rows), 'gpu_max_c': max(gpu), 'acpi_max_c': max(acpi),
            'gpu_min_headroom_c': min(margins), 'fan_max_level': max(fans),
            'violation_samples': sum(bool(r.get('violations')) for r in rows)}


def export(datasets, output):
    output.mkdir(exist_ok=True, parents=True)
    summary = {'schema': 'synapse-lie.tensorfold-reference.v1',
               'scope': 'Complete original TensorFold v0.6.1 plus official recipe patch; upstream HTTP, no owned C17 conversion',
               'definitions': {'prefill_tps': '(physical prompt tokens - engine prefix hits) / upstream prefill_s',
                               'decode_tps': 'completion_tokens / upstream decode_s, including reasoning tokens',
                               'aggregate_http_tps': 'sum actual completion_tokens / concurrent group HTTP wall time; includes prefill',
                               'idle': 'External cooling intervals excluded from request/group metrics',
                               'cache': 'Engine prefix hits recorded; OS page cache uncontrolled'},
               'published_workload_identity': 'Complete historical headline request manifests unavailable; no exact headline parity claim',
               'datasets': {}}
    fields = ['dataset', 'complete', 'name', 'stage', 'clients', 'trial', 'requested_prose_size',
              'prompt_tokens', 'cached', 'new_prompt_tokens', 'max_tokens', 'completion_tokens',
              'reasoning_tokens', 'visible_content_present', 'finish_reason', 'thinking', 'temperature',
              'seed', 'prefill_s', 'prefill_tps', 'ttft', 'answer_ttft', 'decode_s', 'decode_tps',
              'elapsed', 'group_wall_s', 'drafted', 'accepted', 'rounds', 'token_sha', 'output_sha']
    with (output / 'requests.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        for label, data in datasets.items():
            for row in data['rows']:
                writer.writerow(dict(row, dataset=label, complete=data['complete']))
            summary['datasets'][label] = {k: v for k, v in data.items() if k != 'rows'}
            summary['datasets'][label]['completed_requests'] = len(data['rows'])
            summary['datasets'][label]['groups'] = summarize(data)
            summary['datasets'][label]['telemetry'] = telemetry(data['path'])
    (output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    os.environ.setdefault('MPLCONFIGDIR', str(output / 'matplotlib-cache'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def curve(ax, groups, key, label, xkey='context', scale=1):
        groups = [g for g in groups if g.get(key)]
        xs = [g[xkey] / scale for g in groups]
        ys = [g[key]['median'] for g in groups]
        ax.errorbar(xs, ys, yerr=[[g[key]['median'] - g[key]['min'] for g in groups],
                                [g[key]['max'] - g[key]['median'] for g in groups]],
                    marker='o', capsize=3, label=label)

    def save(fig, name):
        svg = output / (name + '.svg')
        fig.savefig(svg)
        svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
        fig.savefig(output / (name + '.png'), dpi=160)
        plt.close(fig)

    baseline = summary['datasets']['baseline']['groups']
    prefill = [g for g in baseline if g['stage'] == 'prefill']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    for ax, key, ylabel in zip(axes, ('prefill_tps', 'ttft'), ('Fresh prefill tokens/s', 'First emitted token seconds')):
        curve(ax, prefill, key, 'Original recipe prose, exact chat counts', scale=1024)
        ax.set(xlabel='Physical prompt tokens (Ki)', ylabel=ylabel)
        ax.grid(alpha=.25)
    fig.suptitle('Original TensorFold v0.6.1 — fresh prefill, n=3 per context\nInt8 KV, SSD PLE, MTP6, vision on; median and observed min/max')
    save(fig, 'prefill')
    for label, data in summary['datasets'].items():
        if not data['complete']:
            continue
        groups = data['groups']
        if any(g['stage'] in ('decode-prose', 'decode-code') for g in groups):
            fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
            for stage in ('decode-prose', 'decode-code'):
                points = [g for g in groups if g['stage'] == stage]
                for ax, key in zip(axes, ('decode_tps', 'aggregate_http_tps')):
                    curve(ax, points, key, stage.removeprefix('decode-'), xkey='clients')
            for ax, ylabel in zip(axes, ('Per-stream decode tokens/s', 'Aggregate HTTP completion tokens/s')):
                ax.set(xlabel='Concurrent clients', ylabel=ylabel, xticks=[1, 2, 4])
                ax.grid(alpha=.25)
                ax.legend()
            fig.suptitle(f'Original TensorFold v0.6.1 — {label}\nOriginal smoke prompts; code includes reasoning; n=5 groups\nIdentical prompts/seeds within concurrent groups; EOS respected')
            save(fig, label + '-decode')
        contexts = [g for g in groups if g['stage'] == 'occupied-context-long-output']
        if contexts:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
            for ax, key, ylabel in zip(axes, ('prefill_tps', 'decode_tps'), ('Fresh prefill tokens/s', 'Per-stream decode tokens/s')):
                curve(ax, contexts, key, 'Additional long-answer prompt', scale=1024)
                ax.set(xlabel='Physical prompt tokens (Ki)', ylabel=ylabel)
                ax.grid(alpha=.25)
            fig.suptitle('Original TensorFold v0.6.1 — occupied-context decode, n=3\n2048 output cap; actual EOS lengths retained; original model/engine unchanged')
            save(fig, 'occupied-context')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', required=True, type=Path)
    p.add_argument('--extended', type=Path)
    p.add_argument('--interrupted', type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    datasets = {'baseline': load(args.baseline)}
    if args.extended:
        datasets['extended'] = load(args.extended)
    if args.interrupted:
        datasets['interrupted-r1'] = load(args.interrupted, require_complete=False)
    summary = export(datasets, args.output)
    print(json.dumps({'output': str(args.output), 'datasets': {k: {'complete': v['complete'], 'completed_requests': v['completed_requests']}
                                                            for k, v in summary['datasets'].items()}}))


if __name__ == '__main__':
    main()
