# SPDX-License-Identifier: MIT
"""Retain the small measured prefill benefit and all signed per-context guards."""
from pathlib import Path
import hashlib,json,datetime
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
save=lambda p,d:Path(p).write_text(json.dumps(d,indent=2)+'\n')
record_path=R/'docs/development/validation/qwen-ssm-q8-buffer-model256k-2026-10-29.json'
r=read(record_path);raw=read(H/'result-timing-checks.json');attribution=read(H/'profile-attribution.json')
assert r['passed']and raw['passed']and attribution['passed']
assert sha(R/r['sample_CSV'])==raw['sample_CSV_sha256']
assert r['artifact_hashes_verified']==148 and r['full_output_input_frontiers']==770
assert r['actual_buffer_ssm_launches_verified']and r['unchanged_other_dispatch_geometry_verified']
assert r['equal_token_aggregate']['PP_delta_percent']>0
assert all(x['PP_delta_percent']>0 for x in r['aggregate_pairs'])
negative=[dict(context=x['context'],PP_delta_percent=x['PP_delta_percent'],pairs=x['pair_changes']['PP'])
    for x in r['points']if max(x['pair_changes']['PP'])<0]
positive=[x['context']for x in r['points']if min(x['pair_changes']['PP'])>0]
assert len(negative)==raw['paired_signs']['PP']['both_negative']
assert len(positive)==raw['paired_signs']['PP']['both_positive']
target=[x['target_kernel_ns']for x in r['diagnostics']]
traced_target_change=(target[1]/target[0]-1)*100
assert all(x['closure_residual_ns']==0 for x in r['diagnostic_profile_ledgers'])
state='MODEL_SMALL_POSITIVE_ACCEPTED_FOR_NORMAL_PREFILL_DELIVERY'
decision=dict(passed=True,measurement_complete=True,state=state,
    accepted_for_normal_prefill_delivery=True,normal_default_changed=False,
    normal_product_delivery_still_pending=True,positive_component_retained=True,
    component_latency_change_percent=r['component_latency_change_percent'],
    model_PP_delta_percent=r['equal_token_aggregate']['PP_delta_percent'],
    model_AR_guard_delta_percent=r['equal_token_aggregate']['AR_delta_percent'],
    aggregate_pairs=r['aggregate_pairs'],per_context_pair_signs=raw['paired_signs'],
    both_negative_PP_cells_retained=negative,both_positive_PP_contexts=positive,
    all_context_PP_noninferiority_proven=False,all_context_AR_noninferiority_proven=False,
    ordinary_AR_dispatch_unchanged=True,causal_AR_gain_established=False,
    traced_SSM_target_change_percent=traced_target_change,
    traced_times_used_for_throughput=False,profile_family_signed_time_closure=True,
    decision_basis='Both full-curve PP pairs improve and85of128cells improve in both;retain the small benefit without a minimum-gain cutoff. Six slightly negative cells and37mixed cells remain. Keep the predeclared2048-row prefill envelope,not a fitted context selector. Decode code/dispatch unchanged;do not claim causal AR improvement.',
    profiling_limit='The separately instrumented candidate trace is slower in SSM and several unchanged families. It proves actual selection/geometry and signed time closure,not the unprofiled throughput improvement or a resource cause.',
    minimum_gain_cutoff=None,post_hoc_context_fit=False,unchanged_full_model_retry_required=False,
    required_next_gate='Build automatic normal bench/server/captured delivery;verify exact accepted GPU body/ABI,old functions/images,shared C17 selector and fallback,then focused real normal-path qualification. R509remains selected until delivery.',
    strong_sha256=r['strong_sha256'],release_sha256=r['release_sha256'],
    independent_timing_check_sha256=sha(H/'result-timing-checks.json'),profile_attribution_sha256=sha(H/'profile-attribution.json'),
    source_sha256=sha(Path(__file__)),MTP_optimization_paused=True,future_grant=False)
save(H/'decision.json',decision)
r.update(state=state,automatic_admission_decision_pending=False,accepted_for_normal_prefill_delivery=True,
    automatic_normal_delivery_accepted=False,normal_product_delivery_still_pending=True,
    decision=str((H/'decision.json').relative_to(R)),decision_sha256=sha(H/'decision.json'),
    independent_timing_check=str((H/'result-timing-checks.json').relative_to(R)),independent_timing_check_sha256=sha(H/'result-timing-checks.json'),
    profile_attribution=str((H/'profile-attribution.json').relative_to(R)),profile_attribution_sha256=sha(H/'profile-attribution.json'),
    per_context_pair_signs=raw['paired_signs'],both_negative_PP_cells_retained=negative,
    all_context_PP_noninferiority_proven=False,all_context_AR_noninferiority_proven=False,
    ordinary_AR_dispatch_unchanged=True,causal_AR_gain_established=False,
    bandwidth_occupancy_cause_measured=False,unchanged_full_model_retry_required=False)
save(record_path,r)
report=R/r['report']
lines=['','## Decision and limits','',
    f"Retain the small measured prefill benefit for automatic normal delivery: equal-token PP {r['equal_token_aggregate']['PP_delta_percent']:+.6f}%,with both complete pairs {r['aggregate_pairs'][0]['PP_delta_percent']:+.6f}/{r['aggregate_pairs'][1]['PP_delta_percent']:+.6f}%.",
    'No minimum-gain cutoff and no fitted context interval. Normal R509 selection',
    'remains until the automatic product/caller delivery gate is complete.',
    f"Both PP pairs improve at{len(positive)}of128contexts;{len(negative)}lose in both and37are mixed. Keep every signed cell and all sample ranges;all-context noninferiority is not proved.",'',
    '| Context with both PP pairs negative | PP change | Pair a | Pair b |',
    '| ---: | ---: | ---: | ---: |']
for row in negative:lines.append(f"| {row['context']} | {row['PP_delta_percent']:+.6f}% | {row['pairs'][0]:+.6f}% | {row['pairs'][1]:+.6f}% |")
lines+=['',
    'AR dispatch and native output IDs remain unchanged. Its observed whole-curve',
    'guard is slightly positive,but the two pairs have opposing signs. No causal',
    'decode acceleration or all-cell AR noninferiority is claimed.',
    f"The instrumented SSM projection/convolution sum changes{traced_target_change:+.6f}% and other unchanged families also slow. These separate traces verify selection and exact signed closure,not throughput or an occupancy/DRAM cause.",
    '[All phase/family intervals and128chunks per arm](SSM-Q8-BUFFER-MODEL256K-R580-FAMILIES.csv).',
    'The independent raw-time assessment rechecks all768warm/measured sample',
    'numerators and both paired sums;the frozen original review is exactly',
    'reproduced on CPU after hash-verified collection. No task-quality claim.',
    'Next: automatic shared normal prefill delivery with exact-body and',
    'fallback/lifetime checks,then focused normal-caller GPU qualification.',
    'There is no need for another unchanged complete256KABBA curve.','']
report.write_text(report.read_text().split('\n## Decision and limits\n',1)[0]+'\n'.join(lines))
cpath=H.parent/'CURRENT.json';c=read(cpath)
c.update(latest_completed_block='R580 full256K model comparison: small PP positive accepted for normal-prefill delivery; product gate pending',
    last_completed_block='R580 model PP+0.132272%,both pairs positive; all148hashes/replay/external scans pass',
    current_goal_turn_classification='progress',owned_gpu_work_remaining=False,active_runtime=None,active_gpu_window=None,
    current_work='R580 full256Kcomparison/independent raw timing/replay/closure complete;small PP positive retained for automatic normal delivery. R509still selected;R583IQ2GPU numerics pending.',
    next_action='Prepare automatic normal shared SSM prefill delivery with exact R580accepted device body/other modules/C17 fallback proof and focused actual normal-caller qualification;then admit the R583IQ2raw/full mixed numerical scope. No unchanged full-model curve retry or MTP resumption.',
    updated_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
c['r580'].update(status=state,record=str(record_path.relative_to(R)),sha256=sha(record_path),GPU_used=True,
    normal_default_changed=False,decision=str((H/'decision.json').relative_to(R)),decision_sha256=sha(H/'decision.json'),
    profile_attribution=str((H/'profile-attribution.json').relative_to(R)),profile_attribution_sha256=sha(H/'profile-attribution.json'))
c['retained_positive_followup']=dict(label='R580 original-Q8 SSM buffer',component='R578-0.689177%latency',
    model_PP_delta_percent=r['equal_token_aggregate']['PP_delta_percent'],normal_delivery_pending=True)
c['last_goal_turn_classification']=dict(classification='progress',evidence=str(record_path.relative_to(R)),owned_window_closed=True)
save(cpath,c)
print(json.dumps(dict(passed=True,state=state,PP_delta_percent=decision['model_PP_delta_percent'],
    paired_signs=raw['paired_signs'],normal_default_changed=False)),flush=True)
