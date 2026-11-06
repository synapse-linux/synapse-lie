# SPDX-License-Identifier: MIT
"""Publish complete measured integer-time cells only after exact saved replay."""
import csv
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def csv_file(name, rows):
    for path in (H / name, D / ('Q8-COMPATIBLE-MODEL256K-R822-' + name.upper())):
        with path.open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
            w.writeheader()
            w.writerows(rows)


p = read(H / 'window-plan.json')
root = H / p['label']
v, replay, driver = (read(H / name) for name in ('verification.json', 'independent-exact-CPU-replay.json', 'actual-window-driver-result.json'))
review, strong, release = (read(root / name) for name in ('independent-review.json', 'strong-closure.json', 'release.json'))
assert v['passed'] and v['external_passed'] and replay['passed']
assert driver['actual_child_exit_code'] == 0 and not driver['timeout'] and driver['error'] is None
assert review['passed'] and review['actual_Q8_CU_mode_launches_verified']
assert review['unchanged_other_dispatch_geometry_verified'] and review['loaded_selected_whole_images_verified']
assert review['excluded_samples'] == 0 and not review['normal_default_changed']
assert sha(root / 'strong-closure.json') == v['strong_sha256'] == release['strong_closure_sha256']
assert sha(root / 'release.json') == v['release_sha256']
assert [q['actual_CU_mode_calls'] for q in review['profiles']] == [0, 228]
assert [q['target_calls'] for q in review['profiles']] == [488, 488]
assert strong['passed'] and release['passed'] and release['future_grant'] is False
samples = []
for i, run in enumerate(review['runs'], 2):
    path = root / (str(i) + '-' + run['case'] + '.jsonl')
    assert sha(path) == strong['artifact_hashes'][path.name]
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert rows[-1] == dict(event='complete', exit_code=0)
    points = [q for q in rows if q['event'] == 'walk_point']
    jobs = [q for q in rows if q['event'] == 'job']
    assert len(points) == len(jobs) == len(run['points']) == 128
    for saved, point, job in zip(run['points'], points, jobs, strict=True):
        assert point['prompt_tokens'] == saved['context']
        assert point['prefill_tokens'] == 2048 and point['output_tokens'] == 128
        assert job['prefill_chunk'] == 2048 and job['output_ids'] == saved['native_output_ids']
        assert len(job['output_ids']) == 128 and point['prefill_scope'] == 'core_sync_elapsed'
        for key in ('prefill_ns', 'decode_ns'):
            assert type(point[key]) is int and point[key] > 0 and point[key] == saved[key]
        row = dict(case=run['case'], arm='candidate' if run['candidate'] else 'control',
                   measured=run['performance_assessed'], context=saved['context'],
                   prefill_ns=point['prefill_ns'], decode_ns=point['decode_ns'],
                   PP_tps=2048e9/point['prefill_ns'], AR_tps=128e9/point['decode_ns'],
                   source=str(path.relative_to(R)), source_sha256=sha(path))
        assert row['PP_tps'] == saved['pp_tps'] == point['prefill_tps']
        assert row['AR_tps'] == saved['tg_tps'] == point['decode_tps']
        samples.append(row)
assert len(samples) == 768 and sum(q['measured'] for q in samples) == 512


def compare(rows):
    arms = {arm: [q for q in rows if q['arm'] == arm] for arm in ('control', 'candidate')}
    assert len(arms['control']) == len(arms['candidate']) > 0
    result = {}
    for phase, key, tokens in [('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128)]:
        values = {arm: len(q)*tokens*1e9/sum(x[key] for x in q) for arm, q in arms.items()}
        result[phase] = dict(control_tps=values['control'], candidate_tps=values['candidate'],
                             delta_percent=(values['candidate']/values['control']-1)*100)
    return result


measured = [q for q in samples if q['measured']]
aggregate = compare(measured)
per_context, orders = [], []
for point in review['points']:
    ctx = point['context']
    result = compare([q for q in measured if q['context'] == ctx])
    for phase in ('PP', 'AR'):
        assert result[phase]['control_tps'] == point['control'][phase]
        assert result[phase]['candidate_tps'] == point['candidate'][phase]
        assert result[phase]['delta_percent'] == point[phase+'_delta_percent']
    per_context.append(dict(context=ctx, **result))
    for suffix, order in [('a', 'AB'), ('b', 'BA')]:
        q = compare([x for x in measured if x['context'] == ctx and x['case'].endswith('-'+suffix)])
        orders.append(dict(context=ctx, order=order, PP_delta_percent=q['PP']['delta_percent'], AR_delta_percent=q['AR']['delta_percent']))
assert [q['context'] for q in per_context] == list(range(2048, 262145, 2048))
whole_orders = {order: compare([q for q in measured if q['case'].endswith('-'+suffix)]) for suffix, order in [('a', 'AB'), ('b', 'BA')]}
ar = [q['AR']['delta_percent'] for q in whole_orders.values()]
decision = 'POSITIVE_AR_BOTH_ORDERS_RETAIN_FOR_NORMAL_DELIVERY' if all(x > 0 for x in ar) else 'NEGATIVE_AR_BOTH_ORDERS_RETAIN_COMPONENT_POSITIVES' if all(x < 0 for x in ar) else 'MIXED_AR_RETAIN_ALL_CONTEXT_AND_ORDER_EVIDENCE'
ledgers = review['profile_ledgers'][0]
assert ledgers['depth'] == 8192
for ledger in ledgers['phase_ledgers'].values():
    assert ledger['closure_residual_ns'] == 0
    assert sum(ledger['kernel_delta_ns'].values()) == ledger['interval_deltas_ns']['kernel_ns']
out = dict(passed=True, decision=decision, aggregate=aggregate, per_context=per_context,
           whole_curve_orders=whole_orders, context_orders=orders,
           actual_original_model_test=True, actual_CU_calls_OFF_ON=[0, 228],
           actual_target_calls_per_diagnostic=488, same_source_R821_macro_OFF_ON=True,
           prefill_dispatch_unchanged=True, all768_unprofiled_samples_retained=True,
           measured_frontiers=512, predeclared_warmup_frontiers=256, diagnostic_frontiers=2,
           all_full128_output_streams_identical=True, excluded_samples=0,
           complete_signed_profile_ledgers=ledgers['phase_ledgers'], exact_CPU_replay=True,
           integer_time_publication_verified=True, external_retirement_passed=True,
           artifact_hashes_verified=v['artifact_hashes_verified'],
           plan_sha256=sha(H/'window-plan.json'), strong_sha256=v['strong_sha256'],
           release_sha256=v['release_sha256'], released_at=release['released_at'],
           selected_normal='R757', normal_artifact_promoted=False, quality_assessed=False,
           MTP_optimization_paused=True, minimum_gain_threshold=None,
           post_hoc_context_fitting=False, hardware_ceiling_proven=False,
           owned_GPU_work_remaining=False, future_grant=False, goal_complete=False)
(H / 'result.json').write_text(json.dumps(out, indent=2) + '\n')
csv_file('samples.csv', samples)
csv_file('orders.csv', orders)
flat = [dict(context=q['context'], control_PP=q['PP']['control_tps'], candidate_PP=q['PP']['candidate_tps'],
             PP_delta_percent=q['PP']['delta_percent'], control_AR=q['AR']['control_tps'],
             candidate_AR=q['AR']['candidate_tps'], AR_delta_percent=q['AR']['delta_percent']) for q in per_context]
csv_file('contexts.csv', flat)
table = '\n'.join(f"| {q['context']//1024}K | {q['control_PP']:.3f} | {q['candidate_PP']:.3f} | {q['PP_delta_percent']:+.6f}% | {q['control_AR']:.4f} | {q['candidate_AR']:.4f} | {q['AR_delta_percent']:+.6f}% |" for q in flat)
report = f'''<!-- SPDX-License-Identifier: MIT -->
# Compatible selective-Q8 original-model test R822

All eight frozen commands, independent remote review, complete collection,
two external retirement scans and exact read-only saved CPU replay pass.
All768 unprofiled samples are retained:256 predeclared warmup frontiers and
512 measured frontiers. PP2048/chunk2048/TG128,C1ordinaryAR,noMTP,same physical
corpus2K..256K every2048;matched R821 captured clients differ only in the
qualified Q8 CU policy. Cache/restore/snapshot/capacity/Yarn2 remain unchanged.

Decision: **{decision}**. Aggregate PP control{aggregate['PP']['control_tps']:.6f},
candidate{aggregate['PP']['candidate_tps']:.6f} t/s
({aggregate['PP']['delta_percent']:+.6f}%);ordinary AR control
{aggregate['AR']['control_tps']:.6f},candidate{aggregate['AR']['candidate_tps']:.6f} t/s
({aggregate['AR']['delta_percent']:+.6f}%). Both order strata are retained in
the CSV and JSON. No minimum gain floor, discarded slow samples or fitted
context selector is applied. Normal R757 remains selected; this report does
not promote an artifact or claim full task quality.

Actual8K/TG4 diagnostic CU counts0/228 of488 ordinary-decode targets;complete
loaded images and unchanged other geometry pass. Both signed phase ledgers
close exactly. Profile timing is separate from the unprofiled throughput.

| Context | Control PP t/s | Candidate PP t/s | Delta PP | Control AR t/s | Candidate AR t/s | Delta AR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
{table}

Plan `{out['plan_sha256']}`;strong `{out['strong_sha256']}`;
release `{out['release_sha256']}` at{out['released_at']}.
{out['artifact_hashes_verified']} artifact hashes and exact saved replay verify.
MTP optimization remains paused. No owned workload or future grant remains.
Evidence:`evidence/q2-ar-prefill-recovery-20261019/r822-q8-compatible-model256k/`.
'''
(D / 'Q8-COMPATIBLE-MODEL256K-R822.md').write_text(report)
print(json.dumps(dict(passed=True, decision=decision, aggregate=aggregate,
                     whole_curve_orders=whole_orders, excluded_samples=0)))
