#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile retained R212 timings; no model execution or cache-policy change."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    return json.loads(path.read_text())


def positive(value):
    return type(value) is int and value > 0


def rate(work, elapsed):
    require(positive(work) and positive(elapsed), 'invalid work/time')
    return work * 1e9 / elapsed


def records(path, tg):
    groups = {'identity': [], 'job': [], 'walk_point': [], 'complete': []}
    with path.open() as stream:
        for line in stream:
            # Every JSON line is parsed; unexpected data cannot hide a parse error.
            row = json.loads(line)
            require(isinstance(row, dict), 'record is not an object')
            if row.get('event') in groups:
                groups[row['event']].append(row)
    require(len(groups['identity']) == len(groups['complete']) == 1, 'lifecycle records')
    identity = groups['identity'][0]
    require(identity['measurement_contract'] == 'core-corpus-walk-v2', 'contract')
    require(identity['execution'] == 'shared-reactive-core', 'core path')
    require(identity['mode'] == 'ar' and identity['users'] == 1, 'phase/cohort')
    require(identity['prefill_chunk'] == 2048 and identity['output_limit'] == tg, 'geometry')
    require(identity['ctx_max'] == 131072 and identity['step_incr'] == 2048, 'depths')
    require(identity['prefix_cache_bytes'] == 0 and not identity['live_session_cache'], 'cache')
    require(identity['ssd_quota_bytes'] == 0, 'disk cache')
    require(groups['complete'][0]['exit_code'] == 0, 'incomplete run')
    require(len(groups['job']) == len(groups['walk_point']) == 64, 'point count')
    for i, (job, point) in enumerate(zip(groups['job'], groups['walk_point'])):
        require(point['point'] == i and job['rep'] == i, 'point sequence')
        require(job['prompt_tokens'] == point['prompt_tokens'] == (i + 1) * 2048, 'frontier')
        require(job['prefill_calls'] == 1 and job['prefill_tokens'] == point['prefill_tokens'] == 2048,
                'new suffix')
        require(job['cached_tokens'] == point['cached_tokens'] == i * 2048, 'restored prefix')
        require(job['checkpoint_replayed_tokens'] == point['replayed_tokens'] == 0, 'replay')
        require(job['output_tokens'] == point['output_tokens'] == tg, 'output work')
        require(job['max_decode_output_tokens'] == 1 and job['decode_calls'] == tg, 'AR calls')
        for phase in ('prefill', 'decode'):
            require(positive(job[phase + '_ns']) and positive(point[phase + '_ns']), 'time')
            require(point[phase + '_ns'] == job['checkpoint_' + phase + '_ns'], 'owner time')
            require(point[phase + '_ns'] >= job[phase + '_ns'], 'clock enclosure')
            tokens = 2048 if phase == 'prefill' else tg
            observed = point[phase + '_tps']
            require(math.isfinite(observed) and
                    math.isclose(observed, rate(tokens, point[phase + '_ns']), rel_tol=1e-12),
                    'rate mismatch')
    return groups


def analyze(root, repository):
    plan = load(root / 'window-plan.json')
    run = root / plan['label']
    require(plan['label'] == 'lie-q2-row-random-buffered-128k-20261022-r212', 'wrong run')
    portable_path = repository / 'docs/development/validation/qwen-row-random-buffered-2026-10-22.json'
    portable = load(portable_path)
    strong_path = run / 'strong-closure.json'
    strong = load(strong_path)
    require(sha(strong_path) == portable['collection']['strong_sha256'], 'strong identity')
    require(sha(run / 'release.json') == portable['collection']['release_sha256'], 'release identity')
    require(sha(root / 'window-plan.json') == strong['plan_sha256'] == portable['plan_sha256'], 'plan identity')
    require(strong['passed'] and portable['model_result_verified'], 'qualification failed')
    require(not portable['numerical_module_changed'], 'module changed')
    hashes = {str(portable_path.relative_to(repository)): sha(portable_path),
              str(strong_path.relative_to(repository)): sha(strong_path),
              str((run / 'release.json').relative_to(repository)): sha(run / 'release.json')}

    def verified(path):
        actual = sha(path)
        require(actual == strong['artifact_hashes'][path.name], 'artifact hash: ' + path.name)
        hashes[str(path.relative_to(repository))] = actual
        return path

    review = load(verified(run / 'independent-review.json'))
    require(review['passed'] and review['original_model_jobs'] == 512 and review['excluded_samples'] == 0,
            'frozen review')
    require(review['all_output_IDs_match_native_R207'], 'output witness')
    summaries, timings = [], {}
    for index, case in enumerate(plan['cases']):
        data = records(verified(run / f'{index}-{case}.jsonl'), 1 if case.startswith('observe-') else 128)
        telemetry = load(verified(run / f'case-{index}-{case}.observations.json'))
        memory = [x['memory_available_kib'] / 1048576 for x in telemetry]
        require(memory and all(math.isfinite(x) and x > 0 for x in memory), 'memory telemetry')
        jobs, points = data['job'], data['walk_point']
        measured = case in plan['measured_cases']
        row = dict(case=case, measured=measured, points=len(points),
                   pp_seconds=sum(x['prefill_ns'] for x in points) / 1e9,
                   ar_seconds=sum(x['decode_ns'] for x in points) / 1e9,
                   checkpoint_capture_seconds=sum(x['checkpoint_capture_ns'] for x in jobs) / 1e9,
                   checkpoint_restore_seconds=sum(x['checkpoint_restore_ns'] for x in jobs) / 1e9,
                   maximum_checkpoint_payload_bytes=max(x['checkpoint_payload_bytes'] for x in jobs),
                   max_queue_ns=max(x['queue_ns'] for x in jobs),
                   memory_available_GiB_min=min(memory), memory_available_GiB_median=statistics.median(memory),
                   max_pp_owner_enclosure_ms=max(p['prefill_ns'] - j['prefill_ns'] for p, j in zip(points, jobs)) / 1e6,
                   max_ar_owner_enclosure_ms=max(p['decode_ns'] - j['decode_ns'] for p, j in zip(points, jobs)) / 1e6)
        if measured:
            row['full_walk_PP'] = 64 * 2048 / row['pp_seconds']
            row['full_walk_AR'] = 64 * 128 / row['ar_seconds']
            timings[case] = points
        summaries.append(row)
    require(list(timings) == ['control-a', 'candidate-a', 'candidate-b', 'control-b'], 'ABBA order')
    cells, counts, bands, totals = [], {}, [], {}
    for phase, key, work in [('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128)]:
        spread_exceeds = sign_changes = 0
        phase_total = {}
        for arm in ('control', 'candidate'):
            total = sum(x[key] for suffix in ('a', 'b') for x in timings[arm + '-' + suffix])
            phase_total[arm + '_seconds'] = total / 1e9
            phase_total[arm + '_tps'] = rate(work * 128, total)
        phase_total['delta_pct'] = 100 * (phase_total['candidate_tps'] / phase_total['control_tps'] - 1)
        totals[phase] = phase_total
        for i in range(64):
            a = [timings['control-' + suffix][i][key] / 1e6 for suffix in ('a', 'b')]
            b = [timings['candidate-' + suffix][i][key] / 1e6 for suffix in ('a', 'b')]
            delta = statistics.mean(b) - statistics.mean(a)
            spread = max(abs(a[1] - a[0]), abs(b[1] - b[0]))
            paired = [b[j] - a[j] for j in (0, 1)]
            spread_exceeds += spread > abs(delta)
            sign_changes += paired[0] * paired[1] < 0
            cells.append(dict(context=(i + 1) * 2048, phase=phase, control_ms=a, candidate_ms=b,
                              mean_candidate_minus_control_ms=delta, maximum_within_arm_difference_ms=spread,
                              adjacent_candidate_minus_control_ms=paired))
        counts[phase] = dict(depths=64, within_arm_difference_exceeds_mean_policy_difference=spread_exceeds,
                             adjacent_comparison_sign_reversals=sign_changes,
                             independence_or_confidence_claim=False)
        for lo, hi in [(2048, 8192), (10240, 32768), (34816, 65536), (67584, 131072)]:
            item = dict(phase=phase, start=lo, end=hi)
            count = (hi - lo) // 2048 + 1
            for arm in ('control', 'candidate'):
                t = sum(x[key] for suffix in ('a', 'b') for x in timings[arm + '-' + suffix]
                        if lo <= x['prompt_tokens'] <= hi)
                item[arm + '_tps'] = rate(work * 2 * count, t)
            item['delta_pct'] = 100 * (item['candidate_tps'] / item['control_tps'] - 1)
            bands.append(item)
    return dict(schema='synapse-lie.qwen-r212-stability-audit.v1', passed=True,
                source_run=plan['label'], source_plan_sha256=strong['plan_sha256'],
                source_strong_sha256=sha(strong_path),
                GPU_used=False, model_run_started=False, new_performance_experiment=False,
                production_changed=False, analysis_sha256=sha(Path(__file__).resolve()),
                source_hashes=hashes, frozen_artifacts_rehashed=len(hashes)-3,
                jobs_rechecked=512, measured_jobs=256, summaries=summaries, cells=cells,
                consistency=counts, complete_walk_aggregate=totals, descriptive_bands=bands,
                limits=['Two samples per arm/cell; no confidence interval or independent-depth assumption.',
                        'Whole-walk aggregates describe this fixed corpus sequence, not another context mix.',
                        'Memory telemetry spans the process, not specific prefill/AR intervals.',
                        'MemAvailable is not PLE page residency, reclaimed bytes or a pressure cause.',
                        'Checkpoint costs are separate; indirect memory interference is not disproved.',
                        'Separate TG1 observers cannot causally explain individual TG128 timings.'])


def self_test():
    require(rate(128, 4000000000) == 32, 'reference rate')
    for work, time in [(0, 1), (1, 0), (True, 1), (1, -1), (128, float('nan'))]:
        try:
            rate(work, time)
        except ValueError:
            continue
        raise ValueError('invalid rate accepted')
    print(json.dumps({'passed': True, 'negative_rate_controls': 5, 'GPU_used': False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.root or not args.output:
        parser.error('--root and --output are required')
    repository = Path(__file__).resolve().parents[1]
    result = analyze(args.root.resolve(), repository)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({k: result[k] for k in ('passed', 'jobs_rechecked', 'frozen_artifacts_rehashed',
                                           'consistency', 'complete_walk_aggregate')}))


if __name__ == '__main__':
    main()
