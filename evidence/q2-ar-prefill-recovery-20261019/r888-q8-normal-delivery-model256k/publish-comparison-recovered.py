# SPDX-License-Identifier: MIT
"""Recompute every completed normal-build ABBA cell; never run a model."""
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path

H = Path(__file__).resolve().parent
CASES = ['control-warmup', 'candidate-warmup', 'control-a', 'candidate-a', 'candidate-b', 'control-b']
PLAN_SHA = 'a42aba427ccbe9b49298f089b327e565c321780a47f8493a61a49593c5638f4d'
RETIREMENT_SHA = '09f0a97a55b71544de3233b37e19d4d9aae49e74e7e3f5b1959ba3d059c6367a'


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def positive_ns(value):
    assert type(value) is int and value > 0
    return value


def summarize(runs, depths):
    assert [r['case'] for r in runs] == CASES
    assert [r['candidate'] for r in runs] == [False, True, False, True, True, False]
    assert [r['performance_assessed'] for r in runs] == [False, False, True, True, True, True]
    assert all(type(r['performance_assessed']) is bool and type(r['candidate']) is bool for r in runs)
    assert depths and all(type(d) is int and d > 0 for d in depths) and depths == sorted(set(depths))
    for run in runs:
        assert [p['context'] for p in run['points']] == depths
        for p in run['points']:
            positive_ns(p['prefill_ns'])
            positive_ns(p['decode_ns'])
    measured = {r['case']: r['points'] for r in runs[2:]}
    rows = []
    for i, depth in enumerate(depths):
        points = {name: values[i] for name, values in measured.items()}
        row = dict(context_tokens=depth,
            all_measured_output_IDs_equal=all(p['native_output_ids'] == points['control-a']['native_output_ids'] for p in points.values()))
        for phase, field, tokens in [('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128)]:
            for case, point in points.items():
                row[case + '_' + phase + '_ns'] = positive_ns(point[field])
                row[case + '_' + phase + '_tps'] = tokens * 1e9 / point[field]
            for arm in ('control', 'candidate'):
                values = [points[arm + '-' + suffix][field] for suffix in ('a', 'b')]
                row[arm + '_' + phase + '_tps'] = 2 * tokens * 1e9 / sum(values)
                rates = [tokens * 1e9 / n for n in values]
                row[arm + '_' + phase + '_range_over_aggregate_pct'] = 100 * (max(rates) - min(rates)) / row[arm + '_' + phase + '_tps']
            row[phase + '_delta_pct'] = 100 * (row['candidate_' + phase + '_tps'] / row['control_' + phase + '_tps'] - 1)
            for suffix in ('a', 'b'):
                a, b = points['control-' + suffix][field], points['candidate-' + suffix][field]
                row[phase + '_pair_' + suffix + '_delta_pct'] = 100 * (a / b - 1)
            row[phase + '_positive_pairs'] = sum(points['candidate-' + s][field] < points['control-' + s][field] for s in ('a', 'b'))
            row[phase + '_negative_pairs'] = sum(points['candidate-' + s][field] > points['control-' + s][field] for s in ('a', 'b'))
        for name, point in points.items():
            for key in ('checkpoint_capture_ns', 'checkpoint_restore_ns', 'total_ns'):
                value = point[key]
                assert type(value) is int and value >= 0
                row[name + '_' + key] = value
        rows.append(row)
    totals = {}
    for phase, field, tokens in [('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128)]:
        result = {}
        for arm in ('control', 'candidate'):
            elapsed = sum(p[field] for suffix in ('a', 'b') for p in measured[arm + '-' + suffix])
            result[arm + '_ns'] = elapsed
            result[arm + '_tps'] = 2 * len(depths) * tokens * 1e9 / elapsed
        result['delta_pct'] = 100 * (result['candidate_tps'] / result['control_tps'] - 1)
        result['order_strata'] = {}
        for suffix in ('a', 'b'):
            a, b = (sum(p[field] for p in measured[arm + '-' + suffix]) for arm in ('control', 'candidate'))
            result['order_strata'][suffix] = dict(control_ns=a, candidate_ns=b, delta_pct=100 * (a / b - 1))
        result['contexts_positive_both_pairs'] = sum(r[phase + '_positive_pairs'] == 2 for r in rows)
        result['contexts_negative_both_pairs'] = sum(r[phase + '_negative_pairs'] == 2 for r in rows)
        result['contexts_mixed_or_tied'] = len(rows) - result['contexts_positive_both_pairs'] - result['contexts_negative_both_pairs']
        totals[phase] = result
    return dict(contexts=len(depths), measured_frontiers=4 * len(depths), warmup_frontiers=2 * len(depths),
        excluded_samples=0, points=rows, totals=totals, all_measured_output_IDs_equal=all(r['all_measured_output_IDs_equal'] for r in rows),
        same_frontier_phase_token_counts=dict(PP=2048, AR=128),
        timing='Original new-suffix core phase ns. Checkpoint capture/restore and whole-job ns retained separately, excluded from PP/AR rates.',
        spread='Range of two observed tps samples divided by the token/time aggregate tps; not a confidence interval.',
        aggregation='Sum tokens divided by sum phase ns. All128 depth cells are matched between arms; warmups never enter totals.')


def compare_saved_points(report, saved):
    assert len(saved) == report['contexts']
    for row, original in zip(report['points'], saved, strict=True):
        assert row['context_tokens'] == original['context']
        for phase in ('PP', 'AR'):
            for arm in ('control', 'candidate'):
                assert math.isclose(row[arm + '_' + phase + '_tps'], original[arm][phase], rel_tol=1e-12, abs_tol=1e-12)
            assert math.isclose(row[phase + '_delta_pct'], original[phase + '_delta_percent'], rel_tol=1e-12, abs_tol=1e-12)
            assert row[phase + '_positive_pairs'] == original[phase + '_positive_pairs']
            for pair in original['pairs'][phase]:
                assert math.isclose(row[phase + '_pair_' + pair['pair'] + '_delta_pct'], pair['throughput_delta_percent'], rel_tol=1e-12, abs_tol=1e-12)
        assert row['all_measured_output_IDs_equal'] is original['all_output_IDs_equal']


def main():
    if not (H / 'verification.json').is_file() or not (H / 'automatic-collection-result.json').is_file():
        print(json.dumps(dict(state='WAITING_FOR_ACTUAL_COMPLETE_COLLECTION', new_GPU_work=False)))
        return 75
    assert sha(H / 'window-plan.json') == PLAN_SHA
    assert type(read(H / 'automatic-collection-result.json')['actual_collection_wrapper_exit_code']) is int
    assert read(H / 'automatic-collection-result.json')['actual_collection_wrapper_exit_code'] == 0
    path = H.parents[2] / 'tools/qualification/q8-normal-delivery-retirement.py'
    assert sha(path) == RETIREMENT_SHA
    spec = importlib.util.spec_from_file_location('complete_normal_campaign_retirement', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    prior = module.bind_collected(H)
    p = read(H / 'window-plan.json')
    root = H / p['label']
    reviewed = read(root / 'independent-review.json')
    assert p['depths'] == list(range(2048, 262145, 2048))
    report = summarize(reviewed['runs'], p['depths'])
    compare_saved_points(report, reviewed['points'])
    assert report['contexts'] == 128 and report['measured_frontiers'] == 512 and report['warmup_frontiers'] == 256
    out = H / 'complete-comparison'
    out.mkdir(exist_ok=False)
    fields = list(report['points'][0])
    with (out / 'all128-contexts.csv').open('x', newline='') as target:
        writer = csv.DictWriter(target, fieldnames=fields, lineterminator='\n')
        writer.writeheader()
        writer.writerows(report['points'])
    report.update(schema='lie.canonical-normal-Q8-comparison.v1', plan_sha256=PLAN_SHA,
        publication_source_sha256=sha(Path(__file__)), retirement_reader_sha256=RETIREMENT_SHA,
        strong_sha256=prior['strong_sha256'], release_sha256=prior['release_sha256'],
        independent_review_sha256=sha(root / 'independent-review.json'),
        collection_verification_sha256=sha(H / 'verification.json'),
        CSV_sha256=sha(out / 'all128-contexts.csv'), original_review_matches=True,
        comparison_scope='Net normal-build delivery, including host observability; not an isolated numerical-leaf effect.',
        actual_new_model_requests=0, new_GPU_work=False, quality_assessed=False,
        promotion_decided=False, normal_default_changed=False, future_grant=False)
    with (out / 'comparison.json').open('x') as target:
        json.dump(report, target, indent=2)
        target.write('\n')
    print(json.dumps({k: report[k] for k in ('schema', 'plan_sha256', 'contexts', 'measured_frontiers', 'warmup_frontiers',
        'excluded_samples', 'totals', 'all_measured_output_IDs_equal', 'original_review_matches', 'promotion_decided', 'new_GPU_work')}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
