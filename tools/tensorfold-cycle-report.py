#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Export the exact-model-bound C1/128K cycle controls as CSV, Markdown and plots."""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import statistics


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True, help='Transported model campaign raw directory')
    parser.add_argument('--performance', type=Path, required=True, help='Transported performance campaign raw directory')
    parser.add_argument('--output', type=Path, required=True, help='New report directory')
    args = parser.parse_args()
    model, performance = read(args.model / 'result.json'), read(args.performance / 'result.json')
    postflight = ('sources_and_artifacts_preserved', 'reference_stopped',
                  'reference_configuration_preserved', 'gpu_free')
    for record in (model, performance):
        require(record['exit_code'] == 0 and not record['errors'] and record.get('ended_ns')
                and all(record.get(key) is True for key in postflight), 'Successful terminal postflight required')
    require(model.get('complete_model_qualified') is True and model.get('fields_compared') == 984
            and model.get('full_vocab_logits_compared') == 256
            and all(model.get(key) is True for key in ('all256_outputs_equal',
                'all256_device_samples_equal', 'final_pending_state_included')), 'Complete model gate required')
    require(performance['model_gate_sha256'] == digest(args.model / 'result.json')
            and performance['compiled_source_manifest_sha256'] == model['compiled_source_manifest_sha256']
            and performance['prompt_sha256'] == model['prompt_sha256'], 'Model/source/prompt binding differs')
    require(performance.get('timings_usable') is True
            and performance.get('diagnostic_capture_enabled') is False
            and performance.get('all256_outputs_equal') is True
            and performance.get('full_output_witnesses') == 8, 'Complete uninstrumented output controls required')
    expected_geometry = {'physical_prompt_tokens': 131072, 'output_tokens': 256,
                         'context_capacity': 262144, 'chunk_limit': 2048,
                         'kv_bits': 8, 'concurrency': 1, 'drafts': False}
    require(all(record.get(key) == value for record in (model, performance)
                for key, value in expected_geometry.items()), 'Fixed AR C1/128K geometry differs')
    require(performance['warmups'] == 1 and performance['repetitions'] == 3,
            'One warmup and three measured controls required')
    expected_ids = read(args.model / 'original.json')['requests'][0]['ids']
    native = [json.loads(line) for line in (args.performance / 'native.jsonl').read_text().splitlines()]
    original = [json.loads(line) for line in (args.performance / 'original.jsonl').read_text().splitlines()]
    spec = importlib.util.spec_from_file_location('cycle_timing',
        Path(__file__).with_name('tensorfold-v061') / 'qwen-cycle-timing.py')
    timing = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(timing)
    supplied = read(args.performance / 'timing-summary.json')
    series = {}
    table = []
    for backend, requests, records in (
            ('native', [r for r in native if r.get('event') == 'request'], native),
            ('original-v061', [r['requests'][0] for r in original if r.get('event') == 'trial'], original)):
        require(len(requests) == 4, 'Complete four-trial inventory required')
        values = []
        for index, request in enumerate(requests):
            require(request['ids'] == expected_ids and request['outputs'] == 256
                    and request['prompt_tokens'] == 131072, 'Whole qualified output sequence differs')
            if backend == 'original-v061':
                require(request['upstream_stats']['cached'] == 0, 'Reused prompt cannot qualify full prefill')
            else:
                require(request['outcome'] == 0, 'Native request failed')
            value = dict(timing.request_timing(backend, request), trial=index, warmup=index == 0)
            require(value == supplied['arms'][backend]['values'][index], 'Recomputed callback timing differs')
            values.append(value)
            table.append({'backend': backend, 'trial': index, 'warmup': index == 0,
                          'prompt_tokens': 131072, 'outputs': 256,
                          'prefill_token_s': value['prefill_token_s'],
                          'decode_token_s': value['decode_token_s'],
                          'ttft_s': value['ttft_ns'] / 1e9,
                          'decode_interval_s': value['inter_output_ns'] / 1e9})
        measured = values[1:]
        summaries = {}
        for metric in ('prefill_token_s', 'decode_token_s', 'ttft_ns'):
            numbers = [r[metric] for r in measured]
            summary = {'minimum': min(numbers), 'median': statistics.median(numbers),
                       'maximum': max(numbers), 'mean': statistics.mean(numbers),
                       'stdev': statistics.stdev(numbers)}
            require(summary == supplied['arms'][backend][metric], 'Recomputed trial summary differs')
            summaries[metric] = summary
        loaded = [r for r in records if r.get('event') == 'loaded']
        require(len(loaded) == 1, 'One resident weight load required')
        series[backend] = {'values': values, 'summary': summaries, 'load_s': loaded[0]['load_ns'] / 1e9}
    ratios = {metric: series['native']['summary'][metric]['median'] /
              series['original-v061']['summary'][metric]['median']
              for metric in ('prefill_token_s', 'decode_token_s')}
    require(ratios == supplied['native_to_original_median_ratios'], 'Median ratios differ')
    report = {'scope': __doc__, 'geometry': expected_geometry, 'warmups': 1, 'repetitions': 3,
              'series': series, 'native_to_original_median_ratios': ratios,
              'native_control_reused_from': performance.get('native_control_reused_from'),
              'original_idle_between_trials_ms': performance.get('original_idle_between_trials_ms', 0),
              'reactive_speedup_established': False, 'complete_conversion_accepted': False,
              'limitations': supplied['limitations'],
              'proof_sha256': {str(root / name): digest(root / name) for root, names in (
                  (args.model, ('result.json', 'original.json', 'fields.json', 'device-samples.json')),
                  (args.performance, ('result.json', 'native.jsonl', 'original.jsonl', 'timing-summary.json')))
                  for name in names}}
    # Validate the optional plotting dependency before creating report artifacts.
    require(importlib.util.find_spec('matplotlib') is not None, 'Installed matplotlib required for plots')
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2) + '\n')
    with (args.output / 'trials.csv').open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    lines = ['# Qwen original pending path: actual C1/128K controls', '',
             'Physical prompt: 131072 tokens; output: 256 AR tokens; capacity: 262144; '
             'chunk: 2048; int8 KV; temperature: 0; seed: 1234; MTP: off.', '',
             'One resident weight load, one warmup and three measured fresh-session trials per backend. '
             'Every complete output sequence matches the qualified model. Original cached prompt tokens: 0.', '',
             '| Backend | Trial | Warmup | Prefill tok/s | Decode tok/s | TTFT s | Decode interval s |',
             '|---|---:|:---:|---:|---:|---:|---:|']
    for row in table:
        lines.append(f"| {row['backend']} | {row['trial']} | {str(row['warmup']).lower()} | "
                     f"{row['prefill_token_s']:.6f} | {row['decode_token_s']:.6f} | "
                     f"{row['ttft_s']:.6f} | {row['decode_interval_s']:.6f} |")
    lines += ['', '| Backend | Load s | Median PP tok/s | Median TG tok/s | Median TTFT s |',
              '|---|---:|---:|---:|---:|']
    for backend, value in series.items():
        summary = value['summary']
        lines.append(f"| {backend} | {value['load_s']:.6f} | {summary['prefill_token_s']['median']:.6f} | "
                     f"{summary['decode_token_s']['median']:.6f} | {summary['ttft_ns']['median']/1e9:.6f} |")
    lines += ['', 'PP = 131072 / request start to first sample. TG = 255 / first-to-last output interval. '
              'TTFT uses the actual first callback timestamp. Load is recorded separately and excluded from TTFT.', '',
              supplied['limitations'] + '. These controls do not establish a reactive speedup or complete conversion.', '']
    (args.output / 'README.md').write_text('\n'.join(lines))
    os.environ['MPLCONFIGDIR'] = str(args.output / 'matplotlib-cache')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout='constrained')
    for axis, (metric, scale, title, unit) in zip(axes, (
            ('prefill_token_s', 1, 'Prefill', 'tokens / second'),
            ('decode_token_s', 1, 'AR decode', 'tokens / second'),
            ('ttft_ns', 1e9, 'Time to first token', 'seconds'))):
        for index, (backend, value) in enumerate(series.items()):
            numbers = [r[metric] / scale for r in value['values'][1:]]
            median = statistics.median(numbers)
            axis.scatter([index - .07, index, index + .07], numbers, color=('tab:blue', 'tab:orange')[index])
            axis.plot([index - .16, index + .16], [median, median], color='black', linewidth=2)
            axis.annotate(f'{median:.2f}', (index, median), xytext=(0, 9), textcoords='offset points', ha='center')
        axis.set_xticks([0, 1], ['Native C', 'TensorFold original'])
        axis.set_ylabel(unit)
        axis.set_title(title)
        axis.set_ylim(bottom=0)
        axis.grid(axis='y', alpha=.25)
    title = 'Qwen C1: 128K prompt, 256 AR outputs; three trials, median shown; no MTP'
    if performance.get('native_control_reused_from'):
        title += '\nNative complete control retained; original cold retry, 30-second idle between trials'
    fig.suptitle(title, fontsize=11)
    fig.savefig(args.output / 'comparison.svg')
    fig.savefig(args.output / 'comparison.png', dpi=160)
    plt.close(fig)
    print(json.dumps({'exit_code': 0, 'output': str(args.output),
                      'native_to_original_median_ratios': ratios}))


if __name__ == '__main__':
    main()
