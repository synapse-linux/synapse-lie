# SPDX-License-Identifier: MIT
"""Qualify the completed paired curve without changing normal model selection."""
import collections
import csv
import hashlib
import json
import math
import os
from pathlib import Path

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
D = ROOT / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert all(os.environ.get(k) == '-1' for k in
           ['HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES'])
assert not (H / 'decision.json').exists(), 'No implicit decision rewrite'
a, v, pub, complete = (read(H / n) for n in
    ['analysis.json', 'verification.json', 'publication-checks.json', 'completion-result.json'])
assert a['passed'] and v['passed'] and pub['passed'] and complete['passed']
assert complete['actual_exit_code'] == 0 and complete['error'] is None
assert a['plan_sha256'] == complete['plan_sha256'] == sha(H / 'window-plan.json')
assert sha(H / 'analysis.json') == pub['analysis_sha256']
assert sha(D / 'Q8-WEIGHT-HINT-MODEL256K-R870.md') == pub['report_sha256']
assert a['artifact_hashes_verified'] == v['artifact_hashes_verified'] == 108
assert a['external_retirement_passed'] and a['CPU_walk_replay_identical']
assert a['actual_frontiers'] == a['samples_retained'] == 768 and a['excluded_samples'] == 0
assert a['all_measured_output_IDs_equal'] and a['ABBA'] and a['same_binary']
assert a['AR_dispatch_changed'] and a['PP_dispatch_unchanged'] and not a['normal_default_changed']
points = a['points']
assert [x['context'] for x in points] == list(range(2048, 262145, 2048))
assert all(x['AR_positive_pairs'] == 2 and x['AR_delta_percent'] > 0 for x in points)
assert all(math.isfinite(value) for x in points for value in x.values() if type(value) is float)
samples = list(csv.DictReader((H / 'all-samples.csv').open()))
assert len(samples) == 768 and sum(x['measured'] == 'True' for x in samples) == 512
totals = {}
for sample in samples:
    if sample['measured'] != 'True':
        continue
    row = totals.setdefault(sample['case'], dict(points=0, PP=0, AR=0))
    row['points'] += 1
    row['PP'] += int(sample['prefill_ns'])
    row['AR'] += int(sample['decode_ns'])
assert list(totals) == ['control-a', 'candidate-a', 'candidate-b', 'control-b']
assert all(x['points'] == 128 for x in totals.values())
pooled = {}
for phase, tokens in [('PP', 2048), ('AR', 128)]:
    control = sum(totals[x][phase] for x in ['control-a', 'control-b'])
    candidate = sum(totals[x][phase] for x in ['candidate-a', 'candidate-b'])
    pooled[phase] = dict(control=256 * tokens * 1e9 / control, candidate=256 * tokens * 1e9 / candidate,
        delta_percent=(control / candidate - 1) * 100,
        pair_a_delta_percent=(totals['control-a'][phase] / totals['candidate-a'][phase] - 1) * 100,
        pair_b_delta_percent=(totals['control-b'][phase] / totals['candidate-b'][phase] - 1) * 100)
assert min(pooled['AR']['pair_a_delta_percent'], pooled['AR']['pair_b_delta_percent']) > 0
result = dict(schema='lie.q8-weight-hint-completed-decision.v1', passed=True,
    state='AR_PERFORMANCE_QUALIFIED_NORMAL_DELIVERY_PENDING',
    plan_sha256=a['plan_sha256'], analysis_sha256=sha(H / 'analysis.json'),
    publication_sha256=sha(H / 'publication-checks.json'), completion_sha256=sha(H / 'completion-result.json'),
    all_contexts=128, AR_contexts_positive_both_orders=128,
    AR_delta_range_percent=[min(x['AR_delta_percent'] for x in points), max(x['AR_delta_percent'] for x in points)],
    PP_guard_positive_pair_counts=dict(collections.Counter(x['PP_positive_pairs'] for x in points)),
    PP_guard_delta_range_percent=[min(x['PP_delta_percent'] for x in points), max(x['PP_delta_percent'] for x in points)],
    pooled_different_context_curve_descriptive_only=pooled,
    minimum_gain_threshold=None, all_measured_output_IDs_equal=True, quality_assessed=False,
    prefill_improvement_claimed=False, PP_guard_cause_not_isolated=True,
    requires_normal_delivery_guard_check=True, retain_small_AR_improvement=True,
    next_action='Integrate the qualified hint in the existing shared C17 ordinary-AR delivery; qualify actual normal link, loaded modules, caller/fallback and PP guards before default promotion.',
    normal_default_changed=False, additional_numerical_variant_started=False,
    strong_sha256=a['strong_sha256'], release_sha256=a['release_sha256'], released_at=a['released_at'],
    source_sha256=sha(Path(__file__)), remote_calls=0, GPU_used=False, future_grant=False)
with (H / 'decision.json').open('x') as out:
    json.dump(result, out, indent=2)
    out.write('\n')
lines = ['<!-- SPDX-License-Identifier: MIT -->', '# Q8 weight hint: positive AR result, normal delivery pending', '',
    'The complete R870 canonical comparison qualifies a small ordinary-AR benefit:',
    'all128 context points improve in both order pairs, from+0.240081% to+0.461049%.',
    'Retain this improvement for shared normal-delivery integration; no arbitrary',
    'minimum gain threshold discards it. The normal default has not changed.', '',
    '| Context | Control PP | Hint PP | PP delta | Control AR | Hint AR | AR delta | AR faster pairs |',
    '| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
for x in points:
    if x['context'] in [2048, 4096, 6144, 8192, 16384, 32768, 65536, 131072, 196608, 262144]:
        lines.append(f"| {x['context']} | {x['control_PP_tps']:.3f} | {x['candidate_PP_tps']:.3f} | {x['PP_delta_percent']:+.4f}% | {x['control_AR_tps']:.5f} | {x['candidate_AR_tps']:.5f} | {x['AR_delta_percent']:+.4f}% | 2/2 |")
lines += ['', 'The unchanged prefill dispatch has mixed guard timings:18cells improve in both',
    'pairs,34worsen in both,and76have opposing signs. Pointwise PP deltas span',
    '-0.221076% to+0.298044%. These observations are retained, not converted into',
    'a prefill gain or silently discarded. Their cause is not isolated by this run.',
    'Across the heterogeneous curve, pooled PP changes-0.023333%;its order pairs',
    'are+0.005149% and-0.051783%. That pooled number is descriptive, not a matched',
    'context cell. Pooled AR changes+0.368366%,with both order pairs positive.', '',
    'Same actual R868 executable, original Q8 weights and arithmetic; two process',
    'warmups then unprofiled ABBA,PP2048/TG128/C1/cache0,noMTP,all2Ksteps to256K.',
    'All768samples retained,512measured; all measured output-ID streams coincide',
    'as diagnostics. No task-quality inference or new precision conversion.',
    'Review,108collected hashes,exact CPU walk replay and external retirement pass.',
    'Remote sampled CPU/GPU peaks87/83C;local publication peak86.875C.', '',
    '[Complete protocol and generated report](Q8-WEIGHT-HINT-MODEL256K-R870.md).',
    '[All128 cells and order pairs](' + os.path.relpath(H / 'all-contexts.csv', D) + ').',
    '[All768 samples](' + os.path.relpath(H / 'all-samples.csv', D) + ').', '',
    'The next step is the existing shared C17 owner/numerical leaf, with explicit',
    'ordinary/non-MTP semantics and measured gfx1151 shapes. No separate bench/',
    'server selector or permanent user option. Normal-link/module/caller checks',
    'and prefill guards remain required before default promotion. Larger PP/AR',
    'targets remain open;this incremental gain does not close them.', '',
    'Strong SHA256:`' + a['strong_sha256'] + '`.',
    'Release SHA256:`' + a['release_sha256'] + '` at`' + a['released_at'] + '`.',
    'No owned job,waiter,reservation or future grant remains from this window.', '']
with (D / 'Q8-WEIGHT-HINT-MODEL256K-R870-DECISION.md').open('x') as out:
    out.write('\n'.join(lines))
print(json.dumps({k: v for k, v in result.items() if k != 'source_sha256'}))
