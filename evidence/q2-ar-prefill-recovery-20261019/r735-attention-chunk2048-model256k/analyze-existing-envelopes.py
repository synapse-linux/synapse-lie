# SPDX-License-Identifier: MIT
"""Inspect existing kernel envelopes after full qualification, without fitting a selector."""
from fractions import Fraction
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
read = lambda p: json.loads(p.read_bytes())
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
plan = read(H / 'window-plan.json')
root = H / plan['label']
result, publication = read(H / 'result.json'), read(H / 'publication-verification.json')
assert result['passed'] and publication['passed']
assert publication['result_sha256'] == sha(H / 'result.json')
review, strong = read(root / 'independent-review.json'), read(root / 'strong-closure.json')
assert sha(root / 'independent-review.json') == strong['independent_review_sha256']
assert review['passed'] and result['plan_sha256'] == sha(H / 'window-plan.json')
runs = [run for run in review['runs'] if run['performance_assessed']]
assert [run['case'] for run in runs] == ['control-a', 'candidate-a', 'candidate-b', 'control-b']
chunks = review['profiles'][0]['chunks']
envelopes = {
    'unchanged_dense': [c['frontier'] for c in chunks if c['target_calls'] == 0],
    'existing_early_variant': [c['frontier'] for c in chunks if c['target_calls'] and not c['late_V']],
    'existing_late_variant': [c['frontier'] for c in chunks if c['target_calls'] and c['late_V']],
}
assert list(map(len, envelopes.values())) == [1, 31, 96]
assert sorted(n for values in envelopes.values() for n in values) == plan['depths']
assert envelopes['existing_early_variant'] == list(range(4096, 65537, 2048))
assert envelopes['existing_late_variant'] == list(range(67584, 262145, 2048))
rows = []
for name, depths in envelopes.items():
    row = dict(envelope=name, contexts=depths, frontiers_per_run=len(depths), phases={})
    for phase, key, tokens in [('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128)]:
        times = {run['case']: sum(p[key] for p in run['points'] if p['context'] in depths) for run in runs}
        control = times['control-a'] + times['control-b']
        candidate = times['candidate-a'] + times['candidate-b']
        count = 2 * len(depths) * tokens
        pairs = {suffix: float(100 * (Fraction(times['control-' + suffix], times['candidate-' + suffix]) - 1))
                 for suffix in ('a', 'b')}
        row['phases'][phase] = dict(control_ns=control, candidate_ns=candidate,
            control_tps=float(Fraction(count * 10**9, control)),
            candidate_tps=float(Fraction(count * 10**9, candidate)),
            delta_percent=float(100 * (Fraction(control, candidate) - 1)),
            order_delta_percent=pairs, run_times_ns=times)
    rows.append(row)
for phase in ('PP', 'AR'):
    for arm in ('control', 'candidate'):
        assert sum(row['phases'][phase][arm + '_ns'] for row in rows) == result['aggregate'][phase][arm + '_ns']
negative = all(row['phases']['PP']['delta_percent'] < 0 and
    all(v < 0 for v in row['phases']['PP']['order_delta_percent'].values()) for row in rows[1:])
assert negative
out = dict(passed=True, CPU_only=True, source_result_sha256=sha(H / 'result.json'),
    source_review_sha256=sha(root / 'independent-review.json'), analyzer_sha256=sha(Path(__file__)),
    grouping_basis='Existing traced early/late kernel predicates, fixed before timings; dense first chunk is unchanged.',
    groups=rows, exact_full_curve_time_partition_verified=True,
    both_existing_specialized_envelopes_PP_negative_in_both_orders=negative,
    positive_PP_contexts_in_both_pairs=[row['context'] for row in result['context_orders']
        if row['AB']['PP_sign'] == row['BA']['PP_sign'] == 1],
    isolated_positive_cells_retained=True, new_selector_admitted=False,
    frozen_global_decision_unchanged=result['decision'], normal_default_changed=False,
    new_model_requests=0, new_GPU_work=False, quality_assessed=False)
(H / 'existing-envelope-analysis.json').write_text(json.dumps(out, indent=2) + '\n')
print(json.dumps(dict(passed=True, both_existing_envelopes_PP_negative=True,
    source_group_sizes=[1, 31, 96], isolated_positive_contexts=out['positive_PP_contexts_in_both_pairs'],
    new_selector_admitted=False, new_GPU_work=False)))
