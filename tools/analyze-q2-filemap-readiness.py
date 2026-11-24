#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile closed R213/R214 file-specific diagnostics, without model access.

This reads saved artifacts only. It does not label profiled rates as throughput,
page-cache insertions as device bytes, or Btrfs extent lookups as decompression.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sys

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'evidence/q2-ar-prefill-recovery-20261019'
OUT = ROOT / 'docs/development/validation/qwen-filemap-readiness-2026-10-22.json'
CSV = ROOT / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/FILEMAP-READINESS-128K.csv'
SVG = CSV.with_suffix('.svg')


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text())


PEAK = 0
def thermal(*_):
    global PEAK
    for hw in Path('/sys/class/hwmon').glob('hwmon*'):
        try:
            name = (hw / 'name').read_text().strip()
        except FileNotFoundError:
            continue
        if name != 'k10temp':
            continue
        for sensor in hw.glob('temp*_input'):
            value = int(sensor.read_text())
            PEAK = max(PEAK, value)
            assert value <= 98000, 'local CPU thermal limit'


def analyze(name):
    home = EVIDENCE / name
    plan = load(home / 'window-plan.json')
    stage = home / plan['label']
    verification = load(home / 'verification.json')
    assert verification['passed'] and verification['external_passed'] and verification['independent_CPU_replay']
    strong, release = load(stage / 'strong-closure.json'), load(stage / 'release.json')
    assert strong['passed'] and strong['plan_sha256'] == sha(home / 'window-plan.json') == sha(stage / 'plan.json')
    assert verification['strong_sha256'] == sha(stage / 'strong-closure.json') == release['strong_closure_sha256']
    assert verification['release_sha256'] == sha(stage / 'release.json')
    external = load(home / 'external-check.json')
    assert external['passed'] and external['model_metadata_unchanged']
    assert external['release_sha256'] == verification['release_sha256']
    assert external['registry_tail']['receipt_sha256'] == external['release_sha256']
    assert len(external['scans']) == 2
    for scan in external['scans']:
        assert not scan['owned_pids'] and not scan['kfd']
        assert all(not members for members in scan['groups'].values())
    assert plan['leases'] == [] and plan['lease_policy'] == release['lease_policy'] == 'owner-waived-five-fds'
    for path, wanted in strong['artifact_hashes'].items():
        local = ROOT / plan['local_inputs'][path] if path == 'qwen-bench' else stage / path
        assert sha(local) == wanted, path
        thermal()
    review = load(stage / 'independent-review.json')
    assert review['passed'] and review['plan_sha256'] == strong['plan_sha256']
    trace = review['trace_attribution']
    assert trace['collector_loss_or_throttle'] is False and trace['physical_IO_bytes_measured'] is False
    assert trace['decompression_time_measured'] is False and trace['overhead_isolated'] is False
    traced = {run['case']: run for run in trace['runs']}
    points = []
    for run_index, run in enumerate(review['runs']):
        case = run['case']
        bench_points = []
        with (stage / f'{run_index}-{case}.jsonl').open() as stream:
            for line in stream:
                if '"walk_point"' in line[:100]:
                    row = json.loads(line)
                    assert row['event'] == 'walk_point'
                    bench_points.append(row)
        assert len(bench_points) == len(run['points'])
        for i, point in enumerate(run['points']):
            s, c = point['service'], point['consumer']
            b = bench_points[i]
            assert b['prompt_tokens'] == point['context'] and b['prefill_tokens'] == 2048
            item = dict(case=case, context=point['context'], service_ms=s['service_ns'] / 1e6,
                late_readiness_ms=max(0, s['ready_ns'] - c['start_ns']) / 1e6,
                diagnostic_PP_ms=b['prefill_ns'] / 1e6,
                read_calls=s['reads']['calls'], read_wall_sum_ms=s['reads']['wall_sum_ns'] / 1e6,
                resident_reads=s['by_residency']['resident']['calls'],
                partial_reads=s['by_residency']['partial']['calls'], absent_reads=s['by_residency']['absent']['calls'],
                slow_reads_1ms=s['reads']['at_least_1ms'],
                resident_median_ns=s['by_residency']['resident']['median_ns'],
                absent_median_ns=s['by_residency']['absent']['median_ns'],
                instrumented=case in traced)
            item['PP_minus_late_readiness_ms'] = item['diagnostic_PP_ms'] - item['late_readiness_ms']
            assert item['PP_minus_late_readiness_ms'] >= 0
            assert item['resident_reads'] + item['partial_reads'] + item['absent_reads'] == item['read_calls']
            if case in traced:
                t = traced[case]['points'][i]
                assert t['context'] == item['context'] and t['reads_with_get_pages'] == t['successful_reads'] == item['read_calls']
                item.update(filemap_get_pages=t['events']['filemap/mm_filemap_get_pages'],
                            useful_read_bytes=t['useful_read_bytes'],
                            page_inserted_bytes=t['page_population_bytes_with_repeats'],
                            unique_page_inserted_bytes=t['unique_populated_file_bytes'],
                            population_to_requested_ratio=t['page_population_to_useful_read_bytes'],
                            populated_pages_outside_current_read=t['events'].get('pages_outside_request_in_same_thread_population', 0),
                            extent_lookups=t['events'].get('btrfs/btrfs_get_extent', 0),
                            mapped_extent_count=t['mapped_extent_count'], extent_flags=t['mapped_extent_flags'],
                            compression_codes=t['file_extent_compression_counts'])
            points.append(item)
    summary = []
    for case in plan['cases']:
        p = [point for point in points if point['case'] == case]
        misses = [point['context'] for point in p if point['absent_reads'] or point['partial_reads']]
        inserted = sum(x.get('page_inserted_bytes', 0) for x in p)
        useful = sum(x.get('useful_read_bytes', 0) for x in p)
        outside = sum(x.get('populated_pages_outside_current_read', 0) for x in p)
        summary.append(dict(case=case, reads=sum(x['read_calls'] for x in p),
            resident_reads=sum(x['resident_reads'] for x in p),
            absent_reads=sum(x['absent_reads'] for x in p), partial_reads=sum(x['partial_reads'] for x in p),
            first_missing_page_depth=min(misses, default=None), depths_with_missing_pages=len(misses),
            max_service_ms=max(x['service_ms'] for x in p), sum_service_ms=sum(x['service_ms'] for x in p),
            sum_late_readiness_ms=sum(x['late_readiness_ms'] for x in p),
            sum_diagnostic_PP_ms=sum(x['diagnostic_PP_ms'] for x in p),
            sum_PP_minus_late_readiness_ms=sum(x['PP_minus_late_readiness_ms'] for x in p),
            useful_read_bytes=useful if case in traced else None,
            page_inserted_bytes=inserted if case in traced else None,
            population_to_requested_ratio=inserted / useful if useful else None,
            inserted_outside_current_request_pct=100 * outside * 4096 / inserted if inserted else None))
    attempts = []
    if (home / 'collection-attempt1.json').exists():
        attempts.append(dict(record=load(home / 'collection-attempt1.json'),
                             record_sha256=sha(home / 'collection-attempt1.json')))
    attempts.append(dict(actual_exit_code=0, model_run_restarted=False,
                         verification_sha256=sha(home / 'verification.json')))
    return dict(run_id=plan['label'], plan_sha256=strong['plan_sha256'],
                verification=verification, cases=summary, points=points,
                admission=load(stage / 'admission.json'), release=release,
                external_verification=external, external_verification_sha256=sha(home / 'external-check.json'),
                collection_attempts=attempts,
                trace_diagnostics=[{k: v for k, v in run.items() if k != 'points'} for run in trace['runs']],
                original_model_jobs=review['original_model_jobs'],
                binary_sha256=plan['selected_binary_sha256'], hip_module_sha256=plan['hip_fatbin_sha256'],
                source_and_input_hashes=plan['staged_sha256'], runner_sha256=plan['runner_source_sha256'],
                performance_assessed=False, quality_assessed=False, default_changed=False)


def main():
    os.environ.update(HIP_VISIBLE_DEVICES='-1', ROCR_VISIBLE_DEVICES='-1', CUDA_VISIBLE_DEVICES='-1')
    os.nice(10)
    resource.setrlimit(resource.RLIMIT_CPU, (180, 180))
    signal.alarm(240)
    signal.signal(signal.SIGVTALRM, thermal)
    signal.setitimer(signal.ITIMER_VIRTUAL, 1, 1)
    thermal()
    runs = [analyze(name) for name in ['r213-row-block-attribution', 'r214-row-filemap128k']]
    cols = ['case', 'context', 'service_ms', 'late_readiness_ms', 'diagnostic_PP_ms',
            'PP_minus_late_readiness_ms', 'read_calls', 'resident_reads',
            'partial_reads', 'absent_reads', 'slow_reads_1ms', 'resident_median_ns', 'absent_median_ns',
            'instrumented', 'filemap_get_pages', 'useful_read_bytes', 'page_inserted_bytes',
            'unique_page_inserted_bytes', 'population_to_requested_ratio', 'populated_pages_outside_current_read',
            'extent_lookups', 'mapped_extent_count']
    with CSV.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=cols, extrasaction='ignore', lineterminator='\n')
        writer.writeheader()
        writer.writerows(runs[-1]['points'])
    os.environ['MPLCONFIGDIR'] = '/tmp/lie-r214-matplotlib'
    import matplotlib
    matplotlib.use('Agg')
    matplotlib.rcParams['svg.hashsalt'] = 'lie-filemap-readiness-r214'
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    for case, color in [('filemap-a', '#1368aa'), ('observer', '#666666'), ('filemap-b', '#b44c00')]:
        points = [point for point in runs[-1]['points'] if point['case'] == case]
        x = [point['context'] / 1024 for point in points]
        axes[0].plot(x, [point['service_ms'] for point in points], label=case, color=color)
        if case != 'observer':
            axes[1].plot(x, [point['page_inserted_bytes'] / 1048576 for point in points], label=case, color=color)
    axes[0].set_ylabel('Reader service (ms)')
    axes[0].set_yscale('symlog', linthresh=15)
    axes[1].set_ylabel('Page-cache insertions (MiB)')
    axes[1].set_xlabel('Physical context (Ki tokens); 2048 new tokens per point')
    for axis in axes:
        axis.grid(alpha=.25)
        axis.legend()
    axes[1].set_xlim(0, 130)
    figure.suptitle('R214: actual row reads through 128K')
    figure.text(.5, .015, 'Instrumented TG1 diagnostics; insertions are not physical disk bytes. No forced cache drop.',
                ha='center', fontsize=9)
    figure.tight_layout(rect=(0, .035, 1, .96))
    figure.savefig(SVG, metadata={'Date': None})
    plt.close(figure)
    SVG.write_text('\n'.join(line.rstrip() for line in SVG.read_text().splitlines()) + '\n')
    thermal()
    result = dict(schema='synapse-lie.filemap-readiness-analysis.v1', passed=True, runs=runs,
                  GPU_used_by_analysis=False, model_access_by_analysis=False,
                  physical_IO_bytes_measured=False, decompression_time_measured=False,
                  causal_observer_overhead_measured=False, remaining_proposal_families=16,
                  new_production_optimization=False, MTP_optimization_paused=True,
                  interval_interpretation='PP minus late readiness is an arithmetic residual, not independently measured GPU time.',
                  insertion_interpretation='Cumulative page-cache insertions in the same reader intervals; not physical disk bytes, simultaneous footprint, or proof of future uselessness.',
                  csv_sha256=sha(CSV), svg_sha256=sha(SVG), analysis_source_sha256=sha(Path(__file__)),
                  local_cpu_peak_mc=PEAK)
    OUT.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(dict(passed=True, runs=[dict(run_id=r['run_id'], cases=r['cases']) for r in runs],
                          analysis_sha256=sha(OUT), local_cpu_peak_mc=PEAK)))


if __name__ == '__main__':
    main()
