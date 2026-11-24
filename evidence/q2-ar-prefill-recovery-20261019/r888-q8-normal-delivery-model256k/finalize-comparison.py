# SPDX-License-Identifier: MIT
"""Publish the completed normal AR result and preserve the unresolved PP guards."""
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
D = R / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


report = read(H / 'complete-comparison/comparison.json')
verified = read(H / 'verification.json')
actual = read(H / 'publication-recovery-thermal/result.json')
assert actual['child_exit_code'] == actual['exit_code'] == 0 and actual['reason'] is None
assert verified['passed'] is verified['external_passed'] is True
assert report['strong_sha256'] == verified['strong_sha256']
assert report['release_sha256'] == verified['release_sha256']
assert report['contexts'] == 128 and report['measured_frontiers'] == 512 and report['warmup_frontiers'] == 256
assert report['excluded_samples'] == 0 and report['original_review_matches'] is True
assert report['totals']['AR']['contexts_positive_both_pairs'] == 128
assert report['all_measured_output_IDs_equal'] is True
pp, ar = report['totals']['PP'], report['totals']['AR']
first = report['points'][0]
assert first['context_tokens'] == 2048 and first['PP_negative_pairs'] == 2
plan = read(H / 'window-plan.json')
release = read(H / plan['label'] / 'release.json')
lines = [
    '## Final completed result, 2026-11-08', '',
    '**Normal ordinary-AR delivery improves at all128contexts in both order pairs.**',
    f"Pointwise AR gains span{min(p['AR_delta_pct'] for p in report['points']):+.6f}%to{max(p['AR_delta_pct'] for p in report['points']):+.6f}%.",
    f"The token/time aggregate across this heterogeneous curve is{ar['control_tps']:.9f}to{ar['candidate_tps']:.9f}tok/s ({ar['delta_pct']:+.6f}%).",
    f"Its two order strata are{ar['order_strata']['a']['delta_pct']:+.6f}%and{ar['order_strata']['b']['delta_pct']:+.6f}%.",
    'Retain the small AR benefit for the measured ordinary/non-MTP envelope;',
    'no minimum gain floor discards it. This is the net normal-build result,',
    'including host observability, not the private numerical-leaf comparison.', '',
    '**Prefill is not qualified as an improvement or as uniformly unchanged.**',
    f"The2K guard is{first['control_PP_tps']:.6f}to{first['candidate_PP_tps']:.6f}tok/s ({first['PP_delta_pct']:+.6f}%),",
    f"with paired deltas{first['PP_pair_a_delta_pct']:+.6f}%/{first['PP_pair_b_delta_pct']:+.6f}%.",
    f"Across all128depth cells,PP has{pp['contexts_positive_both_pairs']}positive-both,{pp['contexts_negative_both_pairs']}negative-both and{pp['contexts_mixed_or_tied']}mixed/tied cells.",
    f"The pooled PP{pp['delta_pct']:+.6f}% has opposite order-stratum signs ({pp['order_strata']['a']['delta_pct']:+.6f}%/{pp['order_strata']['b']['delta_pct']:+.6f}%).",
    'It cannot hide the2K regression or establish a prefill gain. The numerical',
    'prefill dispatch is unchanged;this run does not isolate the guard cause.',
    'Investigate the normal host path before declaring broad non-regression or',
    'fitting a context selector. Normal release/default promotion remains open.', '',
    'All768original samples,512measured and256warmup,are retained. Model/case/',
    'final-review/driver/collection exit0;109artifact hashes and independent',
    'two-scan retirement pass. Every measured output-ID stream matches as a',
    'diagnostic,not a task-quality gate. Original precision/storage are unchanged.',
    f"Release:{release['released_at']}. Strong`{verified['strong_sha256']}`;",
    f"release`{verified['release_sha256']}`. No GPU/model work is repeated.", '',
    'The initial local publication and queued Mini freeze both fail before',
    'new target work because the retirement reader requests a profiler-collection',
    'field instead of the actual canonical-walk field. Original exits1/sources',
    'are retained. The corrected shared reader rehashes all109actual artifacts',
    'and refuses four malformed-schema/completeness controls. CPU-only recovery',
    'reproduces every final-review rate,exit0;all numerical aggregation functions',
    'remain exact. R890 never stages;the requested Mini uses fresh R891 admission.', '',
    '### All128matched context cells', '',
    'PP is2048new physical tokens/chunk2048;AR is128generated tokens,C1,noMTP.',
    'Checkpoint capture/restore are excluded from these phase rates and retained',
    'separately. Every arm,raw ns,observed two-sample range and both order pairs',
    'are in [the complete CSV](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r888-q8-normal-delivery-model256k/complete-comparison/all128-contexts.csv).', '',
    '| Context | Control PP | Candidate PP | PP delta% | PP pair A% | PP pair B% | Control AR | Candidate AR | AR delta% | AR pair A% | AR pair B% |',
    '|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
]
for p in report['points']:
    lines.append(f"|{p['context_tokens']}|{p['control_PP_tps']:.3f}|{p['candidate_PP_tps']:.3f}|{p['PP_delta_pct']:+.6f}|{p['PP_pair_a_delta_pct']:+.6f}|{p['PP_pair_b_delta_pct']:+.6f}|{p['control_AR_tps']:.6f}|{p['candidate_AR_tps']:.6f}|{p['AR_delta_pct']:+.6f}|{p['AR_pair_a_delta_pct']:+.6f}|{p['AR_pair_b_delta_pct']:+.6f}|")
lines += ['', '## Frozen scope and chronological observations (historical)', '']
target = D / 'Q8-NORMAL-DELIVERY-CANONICAL256K-R888.md'
original = target.read_text()
assert '## Final completed result' not in original
title, tail = original.split('\n\n', 1)
text = title + '\n\n' + '\n'.join(lines) + '\n' + tail
text = text.replace('- [ ] Four complete unprofiled ABBA walks and all512measured frontiers.', '- [x] Four complete unprofiled ABBA walks and all512measured frontiers.')
text = text.replace('  Control-a/candidate-a are complete256/256;two measured walks remain at02:10:13UTC.', '  All four measured walks pass;the earlier timestamped observations below remain historical.')
text = text.replace('- [ ] Complete independent review,collection/hash,strong closure and external', '- [x] Complete independent review,collection/hash,strong closure and external')
text = text.replace('- [ ] Assess normal-delivery promotion only from the complete result.', '- [x] Assess the complete result:retain AR gain;keep broad promotion open for PP guards.')
target.write_text(text)
decision = dict(schema='lie.normal-Q8-delivery-completed-decision.v1', passed=True,
    plan_sha256=report['plan_sha256'], AR_performance_qualified=True, AR_contexts_positive_both_orders=128,
    AR_min_delta_percent=min(p['AR_delta_pct'] for p in report['points']),
    AR_max_delta_percent=max(p['AR_delta_pct'] for p in report['points']),
    aggregate_AR_delta_percent=ar['delta_pct'], retain_small_AR_improvement=True, minimum_gain_threshold=None,
    prefill_gain_claimed=False, PP_2K_delta_percent=first['PP_delta_pct'],
    PP_2K_pair_delta_percent=[first['PP_pair_a_delta_pct'], first['PP_pair_b_delta_pct']],
    PP_guard_investigation_open=True, PP_guard_cause_isolated=False, normal_release_promotion_open=True,
    normal_default_changed=False, numerical_source_changed=False, quality_assessed=False,
    strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'], artifact_hashes_verified=109,
    complete_comparison_sha256=sha(H / 'complete-comparison/comparison.json'),
    CSV_sha256=sha(H / 'complete-comparison/all128-contexts.csv'), report_sha256=sha(target),
    retirement_reader_sha256=sha(R / 'tools/qualification/q8-normal-delivery-retirement.py'),
    original_failed_publication_preserved=True, corrected_CPU_publication_exit_code=0,
    finalizer_sha256=sha(Path(__file__)), GPU_restarted=False, new_model_requests=0, future_grant=False)
with (H / 'delivery-decision.json').open('x') as out:
    json.dump(decision, out, indent=2)
    out.write('\n')
with (H / 'complete-comparison-summary.json').open('x') as out:
    json.dump({k: v for k, v in report.items() if k != 'points'}, out, indent=2)
    out.write('\n')
print(json.dumps(decision))
