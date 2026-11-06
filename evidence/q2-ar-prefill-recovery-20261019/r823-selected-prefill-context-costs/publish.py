# SPDX-License-Identifier: MIT
"""Price the existing indexer geometry and reconcile the actual last model gate."""
import csv
import hashlib
import json
from pathlib import Path

H = Path(__file__).resolve().parent
E = H.parent
ROOT = H.parents[2]
D = ROOT/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(p.read_bytes())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def rate_comparison(rows):
    result = {}
    for phase, field, tokens in [('PP', 'prefill_ns', 2048), ('AR', 'decode_ns', 128)]:
        times = {arm: [int(q[field]) for q in rows if q['candidate'] == arm] for arm in ('False', 'True')}
        assert len(times['False']) == len(times['True']) > 0
        rates = {arm: len(values)*tokens*1e9/sum(values) for arm, values in times.items()}
        result[phase] = dict(control_tps=rates['False'], candidate_tps=rates['True'],
                             delta_percent=(rates['True']/rates['False']-1)*100)
    return result


j = read(H/'analysis.json')
assert j['passed'] and j['selected_numeric_control'] == 'R757'
assert read(H/'analysis-thermal/result.json')['exit_code'] == 0
build_dir = E/'r757-q8-cu-normal-build-r6'
bp = read(build_dir/'masked-build-plan.json')
broot = build_dir/bp['label']
bs = read(broot/'strong-closure.json')
source_pins = {}
for name in ['kernels/hip/qwen_flash/indexer.hpp', 'kernels/hip/qwen_flash/indexer_query_pair.hip',
             'kernels/hip/qwen_flash/indexer_float_carry.hip', 'src/models/qwen_indexer_pair.c']:
    retained = broot/'workspace'/name
    pin = sha(retained)
    assert pin == bs['artifact_hashes']['workspace/'+name] == sha(ROOT/name)
    source_pins[name] = pin
roles, budgets = [], []
for p in j['points']:
    names = p['kernel_ns']
    score = sum(ns for name, ns in names.items() if 'IndexerQueryFloatCarry4Score(' in name or '::SelectScoreKernel(' in name)
    mark = sum(ns for name, ns in names.items() if '::SelectMarkKernel(' in name)
    attention = sum(ns for name, ns in names.items() if 'WmmaCausalAttentionKernel' in name or 'WmmaQkTaggedAttentionKernel' in name)
    family = p['family_ns']['attention and indexer']
    assert family >= score+mark+attention
    roles.append(dict(context=p['context'], score_ns=score, mark_ns=mark, WMMA_ns=attention,
                      other_attention_ns=family-score-mark-attention, total_kernel_ns=p['intervals']['kernel_ns']))
    # Qualified ordinary-prefill envelope: 12 sparse layers, ratio4, heads4,
    # dim128, budget512, 2048 causal query rows, 4 exact adjacent-query reuse.
    # These are logical source requests/operations, not observed DRAM traffic.
    start = p['context']-2048
    complete = [(start+t+1)//4 for t in range(2048)]
    scored_keys = sum(q for q in complete if q > 512)
    carried_keys = sum((start+t+4)//4 for t in range(0, 2048, 4) if (start+t+4)//4 > 512)
    budgets.append(dict(context=p['context'], live_F16_key_bytes_per_sparse_layer=p['context']//4*128*2,
                        logical_score_write_bytes=12*scored_keys*4,
                        logical_F32_FMA_terms=12*scored_keys*4*128,
                        logical_four_query_key_requests_bytes=12*carried_keys*128*2,
                        physical_DRAM_bytes_measured=False))
assert budgets[-1]['logical_score_write_bytes'] == 6417260544
assert budgets[-1]['logical_F32_FMA_terms'] == 821409349632
long_old, long_new = roles[63], roles[127]
late_indexer_delta = long_new['score_ns']+long_new['mark_ns']-long_old['score_ns']-long_old['mark_ns']
late_total_delta = long_new['total_kernel_ns']-long_old['total_kernel_ns']
assert late_total_delta == j['signed_context_deltas'][2]['interval_delta_ns']['kernel_ns'] > 0
audit_dir = E/'r785-attention-uniform-keys-normal-model256k/review-recovery'
proof, rates = read(audit_dir/'recovery-proof.json'), read(audit_dir/'rates.json')
assert proof['passed'] and proof['original_review_exit_code'] == proof['original_driver_exit_code'] == 1
assert proof['rates_sha256'] == sha(audit_dir/'rates.json')
assert proof['corrected_review_sha256'] == sha(audit_dir/'corrected-independent-review.json')
assert proof['decision']['state'] == 'FULL_CONTEXT_MODEL_PP_MIXED'
assert proof['decision']['retain_for_normal_delivery'] is False
with (audit_dir/'samples.csv').open() as f:
    samples = list(csv.DictReader(f))
assert len(samples) == 768
measured = [q for q in samples if q['performance_assessed'] == 'True']
assert len(measured) == 512
assert {q['case'] for q in measured} == {'control-a', 'candidate-a', 'candidate-b', 'control-b'}
all_rates = rate_comparison(measured)
for phase in ('PP', 'AR'):
    assert all_rates[phase]['control_tps'] == rates['aggregate'][phase]['control_tps']
    assert all_rates[phase]['candidate_tps'] == rates['aggregate'][phase]['candidate_tps']
    for suffix in ('a', 'b'):
        pair = [q for q in measured if q['case'].endswith('-'+suffix)]
        ratio = rate_comparison(pair)[phase]['delta_percent']
        assert abs(ratio-rates['order_pair_delta_percent'][phase][suffix]) < 1e-10
# These cohorts are the existing source phase boundary, not a fitted cutoff:
# original trace reader uses index0=dense;late=start_pos>=65536.
profile_reader = E/'r785-attention-uniform-keys-normal-model256k/profile-review.py'
assert sha(profile_reader) == j['input_sha256'][str(profile_reader.relative_to(ROOT))]
assert 'late=start>=65536' in profile_reader.read_text()
cohorts = {}
for name, lo, hi in [('first-native', 2048, 2048), ('early', 4096, 65536), ('late', 67584, 262144)]:
    rows = [q for q in measured if lo <= int(q['context']) <= hi]
    cohorts[name] = dict(context_start=lo, context_end=hi, aggregate=rate_comparison(rows),
                         orders={suffix: rate_comparison([q for q in rows if q['case'].endswith('-'+suffix)]) for suffix in ('a', 'b')})
assert all(cohorts['early']['orders'][s]['PP']['delta_percent'] < 0 for s in ('a', 'b'))
assert cohorts['late']['orders']['a']['PP']['delta_percent'] < 0 < cohorts['late']['orders']['b']['PP']['delta_percent']
delivery = dict(passed=True, experiment='R785', original_frozen_review_passed=False,
                original_frozen_review_exit=1, separate_saved_CPU_review_passed=True,
                scope='completed normal-artifact full256K original-model comparison; original failed verdict unchanged',
                source=str((audit_dir/'rates.json').relative_to(ROOT)), source_sha256=sha(audit_dir/'rates.json'),
                recovery_proof=str((audit_dir/'recovery-proof.json').relative_to(ROOT)), recovery_proof_sha256=sha(audit_dir/'recovery-proof.json'),
                aggregate=rates['aggregate'], order_pair_delta_percent=rates['order_pair_delta_percent'],
                source_declared_regime_cohorts=cohorts, decision=proof['decision'],
                prior_R780_positive_preserved=True, all768_samples_retained=True,
                measured_samples=512, normal_artifact_promoted=False, future_grant=False)
(H/'model-delivery-reconciliation.json').write_text(json.dumps(delivery, indent=2)+'\n')
out = dict(passed=True, analysis_sha256=sha(H/'analysis.json'), source_sha256=sha(Path(__file__)),
           retained_R757_source_pins=source_pins, roles=roles, logical_budgets=budgets,
           context128K_to256K_indexer_delta_ns=late_indexer_delta,
           context128K_to256K_total_kernel_delta_ns=late_total_delta,
           indexer_share_of_late_kernel_increase_percent=100*late_indexer_delta/late_total_delta,
           source_cohorts_not_fitted=True, GPU_started=False, model_throughput_newly_measured=False,
           numerical_source_changed=False, normal_selected_changed=False, future_grant=False)
(H/'roles-and-source-budgets.json').write_text(json.dumps(out, indent=2)+'\n')
for name, rows in [('roles.csv', roles), ('logical-budgets.csv', budgets)]:
    with (H/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
contexts = [2048, 8192, 16384, 32768, 65536, 131072, 196608, 262144]
table = []
for ctx in contexts:
    p, r = j['points'][ctx//2048-1], roles[ctx//2048-1]
    table.append(f"| {ctx//1024}K | {p['family_ns']['routed experts and preparation']/1e6:.3f} | {p['family_ns']['dense Q8/F16 matrix projection']/1e6:.3f} | {p['family_ns']['HC projection and mixing']/1e6:.3f} | {r['WMMA_ns']/1e6:.3f} | {r['score_ns']/1e6:.3f} | {r['mark_ns']/1e6:.3f} | {r['total_kernel_ns']/1e6:.3f} |")
table = '\n'.join(table)
change = j['signed_context_deltas'][-1]
attention_share = 100*change['family_delta_ns']['attention and indexer']/change['interval_delta_ns']['kernel_ns']
report = f'''<!-- SPDX-License-Identifier: MIT -->
# R823 selected prefill costs at every physical context

This is local CPU analysis of the exact R757 control in the closed R785 trace.
No new model request or GPU profile is launched. All128 actual chunk2048
boundaries,213756 calls/57 names, counts, geometries and saved phase totals
reproduce. Independent endpoint integration matches the retained interval
oracle;two overlap/gap controls and eight malformed-trace controls pass.
The original R785 failed whole-window verdict remains preserved separately
from its corrected saved-data review and successful control-case review.

## Instrumented milliseconds per one2048-token prefill chunk

These are actual device kernel durations, not canonical PP rates or wall-clock
limits. Every context belongs to one continuous256K profile, not repetitions.

| Context | Routed/preparation | Dense Q8/F16 | HC | WMMA | Indexer score | Indexer mark | All kernels |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{table}

From8K to256K, the kernel sum increases356.175794ms. Attention/indexer explains
{attention_share:.6f}% of that signed increase; the complete family ledger
retains the smaller positive and negative terms. From128K to256K,indexer
score+mark alone increases{late_indexer_delta/1e6:.6f}ms of
{late_total_delta/1e6:.6f}ms total kernel growth
({out['indexer_share_of_late_kernel_increase_percent']:.6f}%). WMMA changes from
218.118661 to229.174870ms. The fixed base cost remains substantial at2K:
routed375.091ms,dense297.292ms,HC302.106ms. The longest-context bottleneck and
the short-context base therefore require separate proposals.

Every complete interval and signed bridge between chunks is retained in CSV;
their spans telescope exactly to191552626518ns. Kernel sum is189823240005ns,
union189823239829ns,gap1729386689ns and overlap176ns. Context deltas preserve
kernel-overlap+gap=span with zero residual. Profile gaps are not measured
production scheduler overhead.

## Current source and logical work

The actually reached long scorer is already `IndexerQueryFloatCarry4Score`;
there is no evidence of a generic post8K fallback in this selected trace.
Its retained R757 sources match current bytes and their original inventory.
F32 queries,exact F16 key widening,the original F32 FMA/reduction tree and
stable512-block rank/mask remain the arithmetic contract. Four-query reuse
and unchanged eight-query negative variants must not be proposed again as
new unmeasured work.

For the qualified12-sparse-layer,ratio4,heads4,dim128,budget512 geometry,
enumerating all causal rows at256K gives6417260544 logical score-write bytes
and821409349632 F32 FMA terms per chunk. The budget file derives all128 rows
from the source formula and includes exact four-query key-request accounting.
These are source requests/operations, not observed DRAM traffic or a bandwidth
ceiling. No new quantization, F32 narrowing or approximate selection is proposed.
Current mark already samples a histogram window,refines exact bits and preserves
lowest-index ties; any different rank strategy needs complete score/mask and
changed-graph comparison before timing. Remaining source/ISA/physical costs
must be established before admitting a new largest-family variant.

## Correct the stale delivery pointer, preserve the earlier positive

The old summary still called the R780 private positive pending normal delivery.
The later completed normal-artifact R785 comparison has separate corrected CPU
review: PP1398.005758 to1397.635507t/s(-0.026484%,orders-0.059217/+0.006261%).
This is mixed,not a qualified normal prefill gain. The original reviewer exit1
is not relabeled as exit0. All768 raw samples and all128 cells remain retained.
The unchanged-decode AR observation is not attributed to the prefill kernel.

Using only its existing source boundary,early4K..64K PP is negative in both
orders(-0.094468/-0.040293%);late66K..256K is mixed(-0.048762/+0.019376%).
No posthoc context table is fitted. The earlier R780 private positive and
individual positive cells remain evidence;none is silently deleted or promoted.
R757 stays selected. R822 is a separate currently active selective-Q8 AR test;
this CPU analysis does not interrupt it or change its immutable inputs.

Next:complete R822 once,then use these current context costs and retained
source/ISA/priced operator records for a distinct large-family hypothesis.
R810 feature64 and R814 vector-epilogue negatives remain negatives;no unchanged
retry or unrelated new GPU window is implied. The2300PP/37AR goal remains open.

Evidence:`evidence/q2-ar-prefill-recovery-20261019/r823-selected-prefill-context-costs/`.
`analysis.json`,all per-context family/kernel/interval CSVs,
`roles-and-source-budgets.json`and`model-delivery-reconciliation.json` bind the
actual inputs,source identities,signed ledgers and preserved verdicts.
'''
(D/'SELECTED-PREFILL-CONTEXT-COSTS-R823.md').write_text(report)
print(json.dumps(dict(passed=True, contexts=128, indexer_late_growth_share_percent=out['indexer_share_of_late_kernel_increase_percent'],
                     attention_full_growth_share_percent=attention_share, last_normal_model_gate='R785 PP mixed;not promoted', GPU_used=False)))
