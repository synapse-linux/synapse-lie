# SPDX-License-Identifier: MIT
"""Report all frozen R216 cells after hash/replay/retirement verification."""
import collections
import copy
import csv
import hashlib
import json
import os
import statistics
import argparse
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('evidence', type=Path, help='Closed R216 evidence directory with verified collection and CPU replay')
H = parser.parse_args().evidence.resolve()


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def csv_rows(name, rows):
    with (H / name).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v
                             for k, v in row.items()})


def plot(points, observations):
    os.environ.setdefault('MPLCONFIGDIR', str(H / 'matplotlib-config'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'svg.fonttype': 'none', 'svg.hashsalt': 'lie-r216-row-parallelism'})
    fig, axes = plt.subplots(3, 2, figsize=(13, 11), sharex=True)
    x = [p['context'] / 1024 for p in points]
    colors = {'control': '#1d4ed8', 'candidate': '#c2410c'}
    for col, phase in enumerate(['PP', 'AR']):
        for arm, color in colors.items():
            axes[0, col].plot(x, [p[arm + '_' + phase] for p in points],
                              color=color, label=arm)
            axes[0, col].fill_between(
                x, [min(p[arm + '_' + phase + '_samples']) for p in points],
                [max(p[arm + '_' + phase + '_samples']) for p in points],
                color=color, alpha=.12)
        axes[0, col].set_title('Uninstrumented PP2048' if phase == 'PP' else 'Uninstrumented AR TG128')
        axes[0, col].set_ylabel('tokens/s')
        axes[0, col].legend()
        changes = [p[phase + '_delta_pct'] for p in points]
        axes[1, col].plot(x, changes, color='#0f766e')
        axes[1, col].axhline(0, color='black', linewidth=.8)
        axes[1, col].scatter([n for n, v in zip(x, changes) if v < 0],
                             [v for v in changes if v < 0], color='#be123c', s=12)
        axes[1, col].set_ylabel('64-reader change (%)')
    for arm, color in colors.items():
        rows = [p for p in observations if p['arm'] == arm]
        assert [p['context'] / 1024 for p in rows] == x
        axes[2, 0].plot(x, [p['submit_to_ready_ms'] for p in rows], color=color, label=arm)
        axes[2, 1].plot(x, [p['submit_ms'] for p in rows], color=color, label=arm)
    axes[2, 0].set_title('Separate TG1 observer: submit start to ready')
    axes[2, 1].set_title('Separate TG1 observer: submission cost')
    for ax in axes[2]:
        ax.set_ylabel('milliseconds')
        ax.set_xlabel('physical context (Ki tokens)')
        ax.legend()
    for ax in axes.flat:
        ax.grid(alpha=.2)
        ax.set_xticks([2, 16, 32, 48, 64, 80, 96, 112, 128])
    fig.suptitle('Same-source bounded 32/64 readers, C1, no MTP\n64 depths; two measured samples per arm/cell; warmups retained separately', fontsize=12)
    fig.tight_layout()
    fig.savefig(H / 'performance-all-depths.svg', metadata={'Date': None})
    svg = H / 'performance-all-depths.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines()) + '\n')
    fig.savefig(H / 'performance-all-depths.png', dpi=110)
    plt.close(fig)


def main():
    plan = json.loads((H / 'window-plan.json').read_text())
    assert plan['schema'] == 'synapse-lie.row-parallelism128k.v1'
    assert plan['staged_sha256']['qwen-control'] == plan['staged_sha256']['qwen-candidate']
    assert plan['staged_sha256']['qwen-observe-control'] == plan['staged_sha256']['qwen-observe-candidate']
    run = H / plan['label']
    review = json.loads((run / 'independent-review.json').read_text())
    verification = json.loads((H / 'verification.json').read_text())
    replay = json.loads((H / 'independent-CPU-replay.json').read_text())
    assert review['passed'] and verification['passed'] and replay['passed']
    assert replay['identical_to_frozen_review'] and verification['external_passed']
    assert review['plan_sha256'] == sha(H / 'window-plan.json') == sha(run / 'plan.json')
    assert review['excluded_samples'] == 0 and review['original_model_jobs'] == 512
    assert review['all_physical_IDs_identical'] and review['all_output_IDs_match_native_R207']
    frontier_jobs = 0
    for index, case in enumerate(plan['cases']):
        count = 0
        with (run / f'{index}-{case}.jsonl').open() as stream:
            for line in stream:
                if ('"event":"job"' not in line[:64] and
                        '"event": "job"' not in line[:64]):
                    continue
                job = json.loads(line)
                assert job['event'] == 'job'
                assert job['prefill_tokens'] == 2048 and job['prefill_calls'] == 1
                assert job['checkpoint_replayed_tokens'] == 0
                assert job['cached_tokens'] + 2048 == job['prompt_tokens']
                count += 1
        assert count == 64
        frontier_jobs += count
    assert frontier_jobs == 512
    measured = [r for r in review['runs'] if not r['warmup']]
    assert [r['case'] for r in measured] == ['control-a', 'candidate-a', 'candidate-b', 'control-b']
    points = copy.deepcopy(review['points'])
    assert [p['context'] for p in points] == list(range(2048, 131073, 2048))
    for index, point in enumerate(points):
        point['adjacent_AR_pair_delta_pct'] = [
            100 * (measured[j]['measurements'][index]['tg_tps'] /
                   measured[i]['measurements'][index]['tg_tps'] - 1)
            for i, j in [(0, 1), (3, 2)]]
        for arm, candidate in [('control', False), ('candidate', True)]:
            values = [r['measurements'][index] for r in measured if r['candidate'] == candidate]
            assert all(v['context'] == point['context'] for v in values)
            for phase, timekey, work in [('PP', 'prefill_ns', 4096e9), ('AR', 'decode_ns', 256e9)]:
                assert point[arm + '_' + phase] == work / sum(v[timekey] for v in values)
                samples = point[arm + '_' + phase + '_samples']
                point[arm + '_' + phase + '_spread_pct'] = 100 * (max(samples) - min(samples)) / point[arm + '_' + phase]
        for phase in ['PP', 'AR']:
            a, b = [point[arm + '_' + phase + '_samples'] for arm in ['control', 'candidate']]
            point[phase + '_observed_range_relation'] = (
                'candidate_above_control_range' if min(b) > max(a) else
                'candidate_below_control_range' if max(b) < min(a) else 'overlapping_observed_ranges')
    consumer_parts = {}
    for index, case in enumerate(plan['cases']):
        if not case.startswith('observe-'): continue
        lines=(run/(str(index)+'-'+case+'.log')).read_text().splitlines()
        rows=[json.loads(line) for line in lines if line.startswith('{"ple_dependency_probe"')]
        waits=[row for row in rows if row['event']=='reader_wait']
        assert len(waits)==64
        consumer_parts[case]=[dict(
            prepare_lead_ns=max(0,w['start_ns']-w['submitted_ns']),
            overlapped_service_ns=min(w['ready_ns']-w['submitted_ns'], max(0,w['start_ns']-w['submitted_ns'])),
            exposed_wait_ns=max(0,w['ready_ns']-max(w['submitted_ns'],w['start_ns'])),
            post_ready_return_ns=w['end_ns']-max(w['ready_ns'],w['start_ns']),
            ready_before_consumer=w['ready_ns']<=w['start_ns']) for w in waits]
        assert all(x['post_ready_return_ns']>=0 for x in consumer_parts[case])
        for raw, parts in zip(waits, consumer_parts[case]):
            assert raw['start_ns'] >= raw['submitted_ns']
            assert parts['overlapped_service_ns'] + parts['exposed_wait_ns'] == raw['ready_ns'] - raw['submitted_ns']
            assert parts['exposed_wait_ns'] + parts['post_ready_return_ns'] == raw['end_ns'] - raw['start_ns']
    observed = []
    observation_summary = {}
    for obs in review['observations']:
        arm = obs['case'].removeprefix('observe-')
        assert arm in ('control', 'candidate') and len(obs['points']) == 64
        for index,p in enumerate(obs['points']):
            counters = p['since_previous_large_completion']
            assert counters['read_calls'] + counters['cache_hits'] == counters['unique_rows']
            assert counters['read_bytes'] == 320 * counters['read_calls']
            observed.append(dict(arm=arm, context=p['context'],
                **{key.removesuffix('_ns') + '_ms': p[key] / 1e6 for key in (
                    'submit_ns', 'reader_service_ns', 'submit_to_ready_ns', 'wait_call_ns', 'stage_copy_ns')},
                **{key.removesuffix('_ns')+'_ms':value/1e6 for key,value in consumer_parts[obs['case']][index].items() if key.endswith('_ns')},
                ready_before_consumer=consumer_parts[obs['case']][index]['ready_before_consumer'],
                **counters, interval_hit_pct=100 * counters['cache_hits'] / counters['unique_rows'],
                counter_scope=p['counter_scope']))
        total = obs['points'][-1]['cumulative_counters']
        assert all(sum(p['since_previous_large_completion'][k] for p in obs['points']) == v for k, v in total.items())
        observation_summary[arm] = dict(cumulative_through_last_large_completion=total,
            hit_pct=100 * total['cache_hits'] / total['unique_rows'],
            summed_large_gather_submit_ms=sum(p['submit_ns'] for p in obs['points']) / 1e6,
            summed_large_gather_submit_to_ready_ms=sum(p['submit_to_ready_ns'] for p in obs['points']) / 1e6,
            summed_exposed_wait_ms=sum(x['exposed_wait_ns']for x in consumer_parts[obs['case']])/1e6,
            limits='One observer walk per arm, TG1, separate from throughput. Counter deltas include intervening small AR requests and exclude final decode after last large completion. Durations are not independent additive phase costs.')
    summary = {}
    for phase in ['PP', 'AR']:
        key, pair = phase + '_delta_pct', 'adjacent_' + phase + '_pair_delta_pct'
        summary[phase] = dict(
            positive_cells=sum(p[key] > 0 for p in points),
            negative_cells=sum(p[key] < 0 for p in points),
            both_adjacent_pairs_positive=sum(all(v > 0 for v in p[pair]) for p in points),
            both_adjacent_pairs_negative=sum(all(v < 0 for v in p[pair]) for p in points),
            range_relations=dict(collections.Counter(p[phase + '_observed_range_relation'] for p in points)),
            worst_cells=[dict(context=p['context'], delta_pct=p[key]) for p in sorted(points, key=lambda p: p[key])[:8]],
            best_cells=[dict(context=p['context'], delta_pct=p[key]) for p in sorted(points, key=lambda p: -p[key])[:8]],
            slowest_contexts={arm: [dict(context=p['context'], tokens_per_second=p[arm + '_' + phase])
                for p in sorted(points, key=lambda p: p[arm + '_' + phase])[:8]] for arm in ['control', 'candidate']})
    peaks, telemetry_cases = {}, []
    for path in sorted(run.glob('*.observations.json')):
        numeric = collections.defaultdict(list)
        for row in json.loads(path.read_text()):
            for key, value in row['sensors'].items():
                if isinstance(value, str) and value.isdecimal():
                    value = int(value)
                if isinstance(value, (int, float)):
                    numeric[key].append(value)
                    if '/temp' in key and key.endswith('_input'):
                        peaks[key] = max(peaks.get(key, value), value)
        telemetry_cases.append(dict(file=path.name, numeric_sensors={k: dict(samples=len(v), minimum=min(v),
            median=statistics.median(v), maximum=max(v)) for k, v in numeric.items()}))
    process_costs = []
    for index, case in enumerate(plan['cases']):
        usage_path = run / f'case-{index}-{case}.usage.json'
        usage = json.loads(usage_path.read_text())
        assert usage['actual_exit_code'] == 0
        process_costs.append(dict(case=case, source_sha256=sha(usage_path), **usage))
    output = dict(SPDX_License_Identifier='MIT', schema='synapse-lie.row-parallelism128k-result.v1',
        plan_sha256=sha(H / 'window-plan.json'), review_sha256=sha(run / 'independent-review.json'),
        report_source_sha256=sha(Path(__file__)), points=points, observed_changes=summary,
        observations=observed, observation_summary=observation_summary,
        predeclared_warmups=[r for r in review['runs'] if r['warmup']],
        collection=verification, independent_CPU_replay=replay,
        counts={k: review[k] for k in ['original_model_jobs', 'measured_model_jobs', 'predeclared_warmup_model_jobs', 'observed_model_jobs', 'excluded_samples']},
        numerical_module_changed=False, all_native_output_IDs_identical=True,
        frontier_contract=dict(jobs=frontier_jobs, new_tokens_per_job=2048,
            prefill_calls_per_job=1, checkpoint_replayed_tokens=0,
            current_job_has_second_pending_prompt_chunk=False,
            scope='Verified native job counters; the next corpus point is a later request, not an admitted lookahead input.'),
        measurement='core-corpus-walk-v2; C1 AR; PP2048/chunk2048/TG128; RAM0/liveOFF/SSD0; exact prefix snapshots unchanged',
        limits='Two measured samples per arm/depth; depths are different corpus chunks, not repetitions. One separate TG1 observer per arm. Observed ranges are not statistical confidence intervals. Read timing does not measure physical SSD traffic or a bandwidth ceiling. No MTP, 256K, concurrency, HTTP or task-quality qualification.',
        telemetry=dict(peak_millidegrees_c=peaks, cases=telemetry_cases, process_costs=process_costs,
                       scope='Whole process, including loading; not phase-isolated telemetry. Kernel, filesystem and asynchronous work are not attributed by these process totals.'),
        default_enabled=False, decision='No automatic promotion from audit or numerical pass; matched performance and resource findings require explicit review.')
    (H / 'result.json').write_text(json.dumps(output, indent=2) + '\n')
    csv_rows('performance-all-depths.csv', points)
    csv_rows('readiness-all-depths.csv', observed)
    table = ['| Context | Control PP | Candidate PP | Change | Control AR | Candidate AR | Change |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for p in points:
        table.append(f"| {p['context'] // 1024}K | {p['control_PP']:.3f} | {p['candidate_PP']:.3f} | {p['PP_delta_pct']:+.3f}% | {p['control_AR']:.4f} | {p['candidate_AR']:.4f} | {p['AR_delta_pct']:+.3f}% |")
    (H / 'TABLES.md').write_text('<!-- SPDX-License-Identifier: MIT -->\n# Bounded 32/64 readers: all measured depths\n\n'
        'Same-binary 32/64 reader pool, two measured samples per arm/cell. Rates use work divided by summed phase time. '
        'Two warmup walks and two TG1 observer walks remain separate. No slow sample excluded.\n\n'
        + '\n'.join(table) + '\n')
    plot(points, observed)
    print(json.dumps(dict(passed=True, summary=summary, observation_summary=observation_summary,
                          thermal_peaks=peaks, collection=verification)))


if __name__ == '__main__':
    main()
