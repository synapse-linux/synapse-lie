# SPDX-License-Identifier: MIT
"""Publish all fixed model samples and signed profiles; no fitted selection."""
from pathlib import Path
import base64,csv,hashlib,json
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
plan=read(H/'window-plan.json');want=sha(H/'window-plan.json');r=H/plan['label']
assert want==(H/'window-plan.sha256').read_text().strip()
v=read(H/'verification.json');replay=read(H/'independent-exact-CPU-replay.json')
driver=read(H/'actual-window-driver-result.json');strong=read(r/'strong-closure.json');release=read(r/'release.json')
assert v['passed']and v['external_passed']and v['actual_launch_exit']==0
assert driver['actual_child_exit_code']==0 and not driver['timeout']and driver['error']is None
assert strong['passed']and release['passed']and strong['independent_review_exit_code']==0
assert len(strong['artifact_hashes'])==v['artifact_hashes_verified']==148
assert sha(r/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(r/'release.json')==v['release_sha256']
assert replay['passed']and replay['saved_review_exactly_reproduced']and replay['artifact_hashes_verified']==148
assert replay['saved_artifact_hashes_reverified_after_replay']
assert read(H/'replay-thermal/result.json')['exit_code']==0
data=read(r/'independent-review.json');assert data['passed']and data['excluded_samples']==0
measured=[x for x in data['runs']if x['performance_assessed']]
assert[x['case']for x in measured]==['control-a','candidate-a','candidate-b','control-b']
def aggregate(runs,key,tokens):
    points=[point for run in runs for point in run['points']]
    return len(points)*tokens*1e9/sum(x[key]for x in points)
whole={};pair_changes={}
for phase,key,tokens in [('PP','prefill_ns',2048),('AR','decode_ns',128)]:
    by_arm={arm:aggregate([x for x in measured if x['candidate']is arm],key,tokens)for arm in [False,True]}
    whole[phase]=dict(control_tps=by_arm[False],candidate_tps=by_arm[True],
        delta_percent=100*(by_arm[True]/by_arm[False]-1))
    pair_changes[phase]={}
    for suffix in ['a','b']:
        control=next(x for x in measured if x['case']=='control-'+suffix)
        candidate=next(x for x in measured if x['case']=='candidate-'+suffix)
        a=sum(x[key]for x in control['points']);b=sum(x[key]for x in candidate['points'])
        pair_changes[phase][suffix]=100*(a/b-1)
assert whole['PP']['delta_percent']>0 and all(v>0 for v in pair_changes['PP'].values())
assert all(v>0 for v in pair_changes['AR'].values())
run_rates={x['case']:dict(PP=aggregate([x],'prefill_ns',2048),AR=aggregate([x],'decode_ns',128))for x in measured}
assert min(x['PP']for n,x in run_rates.items()if n.startswith('candidate'))>max(x['PP']for n,x in run_rates.items()if n.startswith('control'))
profiles=data['profiles'];assert len(profiles)==2
assert[profile['actual_global32_calls']for profile in profiles]==[0,192]
assert all(x['actual_native_tail_calls']==384 and x['actual_late_fallback_calls']==192 for x in profiles)
assert profiles[0]['decode_counts']==profiles[1]['decode_counts']
assert data['profile_ledgers'][0]['closure_residual_ns']==0
peak={}
for path in r.glob('*.observations.json'):
    for row in read(path):
        for name,value in row['sensors'].items():
            if name.startswith(('k10temp/temp','amdgpu/temp'))and name.endswith('_input'):
                device=name.split('/')[0];peak[device]=max(peak.get(device,-999999),value)
assert peak['k10temp']<=100000
decision=dict(passed=True,state='MODEL_SMALL_POSITIVE_ACCEPTED_FOR_NORMAL_PREFILL_DELIVERY',
    plan_sha256=want,normal_selected_artifact_changed=False,
    accepted_for_normal_prefill_delivery=True,automatic_normal_delivery_accepted=False,
    complete_model_overhead_included=True,aggregate=whole,whole_curve_pair_delta_percent=pair_changes,
    all_candidate_whole_curve_PP_samples_above_all_controls=True,all_cell_PP_noninferiority_proven=False,
    per_cell_negative_retained=[x for x in data['points']if x['PP_delta_percent']<0],
    no_minimum_gain_cutoff=True,no_post_hoc_context_fit=True,excluded_samples=0,
    causal_resource_explanation_established=False,profile_timing_is_not_throughput=True,
    ordinary_AR_dispatch_changed=False,causal_AR_kernel_speedup_claimed=False,
    component_positive_preserved=True,buffer32_private_OFF=True,
    normal_scope=dict(physical_frontier=[2048,8192],chunk=2048,C1=True,ordinary_AR_prefill_only=True),
    next='Prepare automatic normal source/products from the exact R588body and qualify actual automatic caller/images/native fallbacks before selected-build replacement. No unchanged component/model retry.',
    selected_normal_build='build/q2-ssm-q8-buffer-normal-r584',MTP_optimization_paused=True,
    quality_assessed=False,future_grant=False,broader_targets_open=True)
write(H/'decision.json',decision)
profile_details=dict(performance_assessed=False,complete_signed_ledgers=data['profile_ledgers'],
    complete_profile_operator_times_ns={x['case']:x['target_ns']for x in profiles},
    all_prefill_interval_totals={x['case']:x['prefill']for x in profiles},
    per_chunk_operator_delta_ns=[dict(frontier=a['frontier'],control_ns=a['target_ns'],
        candidate_ns=b['target_ns'],delta_ns=b['target_ns']-a['target_ns'])
        for a,b in zip(profiles[0]['chunks'],profiles[1]['chunks'],strict=True)],
    no_causal_occupancy_bandwidth_or_throughput_attribution=True)
write(H/'profile-attribution.json',profile_details)
dest=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
with(dest/'IQ2-GLOBAL32-MODEL8K-R589-SAMPLES.csv').open('w',newline='')as f:
    fields=['case','candidate','performance_assessed','predeclared_process_warmup','context',
        'prefill_ns','decode_ns','pp_tps','tg_tps','total_ns','checkpoint_capture_ns','checkpoint_restore_ns','snapshot_payload_bytes']
    writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
    for run in data['runs']:
        for point in run['points']:
            row={key:run[key]for key in fields[:4]};row.update({key:point[key]for key in fields[4:]});writer.writerow(row)
receipt_path=R/'docs/development/validation/qwen-iq2-global32-model8k-2026-10-30.json'
receipt=dict(passed=True,GPU_used=True,original_model_inference=True,plan_sha256=want,
    label=plan['label'],actual_admission=read(r/'admission.json'),released_at=release['released_at'],
    command_exit_codes=[x['actual_exit_code']for x in strong['commands']],independent_review_exit_code=0,
    artifact_hashes_verified=148,exact_independent_CPU_replay=True,external_two_scans_passed=True,
    scans_before_independent_local_CPU_replay=True,model_metadata_unchanged=True,
    full_original_model_frontiers=26,full128ID_vectors_checked=24,profile16K_TG1_outputs_checked=2,
    actual_global32_calls_in_ON_profile=192,native_tail_calls_per_profile=384,native_late_calls_per_profile=192,
    native_AR_counts_and_all_other_launch_geometries_preserved=True,
    actual_selected_whole_loaded_images_verified=True,complete_loaded_module_inventory_proven=False,
    source_formats_values_rounding_and_math_preserved=True,new_precision_narrowing=False,
    accepted_for_normal_prefill_delivery=True,automatic_normal_delivery_accepted=False,
    normal_default_changed=False,all_cell_PP_noninferiority_proven=False,
    aggregate=whole,whole_curve_pair_delta_percent=pair_changes,per_context=data['points'],
    run_rates=run_rates,decision=str((H/'decision.json').relative_to(R)),decision_sha256=sha(H/'decision.json'),
    profile_attribution=str((H/'profile-attribution.json').relative_to(R)),profile_attribution_sha256=sha(H/'profile-attribution.json'),
    profile_kernel_delta_ns=data['profile_ledgers'][0]['interval_deltas_ns']['kernel_ns'],
    profile_span_delta_ns=data['profile_ledgers'][0]['interval_deltas_ns']['span_ns'],
    profile_operator_delta_ns=profiles[1]['target_ns']-profiles[0]['target_ns'],
    profile_timing_is_not_throughput=True,causal_resource_explanation_established=False,
    minimum_gain_cutoff=None,post_hoc_context_fit=False,excluded_samples=0,quality_assessed=False,
    CPU_limit_C=100,CPU_peak_C=peak['k10temp']/1000,GPU_peak_C=peak['amdgpu']/1000,
    lease_policy=plan['lease_policy'],leases=[],ports=[],
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
    local_driver_elapsed_s=driver['elapsed_s'],model_stage_through_release_scope_bounded=True,
    method_CPU_refusals=len(read(H/'method-checks.json')['negative_controls']),
    fresh_state_CPU_refusals=len(read(H/'freeze-checks.json')['invalid_fresh_states_rejected']),
    unchanged_owner_helpers=24,initial_two_local_method_exit1_retained=True,
    initial_method_issue='The wrong-selector fixture closure reused the final case Boolean;corrected to the current command Boolean before freeze. No GPU/model work occurred for those local attempts.',
    selected_normal_build='build/q2-ssm-q8-buffer-normal-r584',MTP_optimization_paused=True,
    current_owned_GPU_work_remaining=False,future_grant=False,broader_goal_complete=False)
write(receipt_path,receipt);write(H/'result.json',receipt)
table='\n'.join(f"| {x['context']//1024}K | {x['control']['PP']:.3f} | {x['candidate']['PP']:.3f} | {x['PP_delta_percent']:+.4f}% | {x['PP_positive_pairs']}/2 |"for x in data['points'])
report=f'''<!-- SPDX-License-Identifier: MIT -->
# Original-IQ2 global32 actual-model comparison — R589

The small positive passes the actual shared-model gate and is retained for
automatic normal-prefill delivery. R584 remains selected until the automatic
source/products and actual normal caller are qualified. MTP stays paused.

Same R588 captured binary OFF/ON,original physical corpus,C1AR/noMTP,
PP2048/chunk2048/TG128,capacity262273,RAM0/liveOFF/SSD0;two process warmups,
then control-a/candidate-a/candidate-b/control-b. Two separate16K/TG1profiles
check actual early selection and late native fallback;their timing is diagnostic.

| Context | Native PP t/s | Global32 PP t/s | Change | Favorable pairs |
|---|---:|---:|---:|---:|
{table}

Equal-token aggregate PP {whole['PP']['control_tps']:.6f} to
{whole['PP']['candidate_tps']:.6f}t/s,{whole['PP']['delta_percent']:+.6f}%.
Whole-curve pairs {pair_changes['PP']['a']:+.6f}/{pair_changes['PP']['b']:+.6f}%.
Both candidate full-curve PP samples exceed both controls. All24warm/measured
samples remain in the CSV.8Kmean loses0.041774%,and4K/8Keach have an opposed
pair. No all-cell noninferiority,statistical-significance or fitted cutoff claim.
The qualified small benefit is kept without an arbitrary minimum gain floor.

Ordinary AR guard {whole['AR']['control_tps']:.6f} to
{whole['AR']['candidate_tps']:.6f}t/s,{whole['AR']['delta_percent']:+.6f}%.
Decode dispatch and all output IDs remain unchanged;no causal AR kernel gain.

All8commands,masked preflights and frozen full review exit0.26original-model
frontiers,24full128-IDvectors,two16K/TG1outputs and both complete selected
loaded images pass. The ONprofile launches192global32calls only in its first
four chunks;both profiles retain384native BN64tails and192late native calls,
with zero target in ordinary decode. All other kernel counts/geometries agree.
148hashes,two external retirement scans and exact unchanged saved-review CPU
replay pass. No task-quality assessment or complete loaded-module census.

The diagnostic16Kprofile goes the other way:complete target operator
1700.043855to1703.280019ms,and total prefill span10515.111365to10548.053294ms.
Every signed per-family/per-chunk/gap delta remains;ledger residual0.
Unchanged families also move. These profiles cannot establish the unprofiled
gain's mechanism,measured DRAMbandwidth or occupancy. No repeated trace is
selected to obtain a preferred sign.

Admitted{receipt['actual_admission']['at']},released{receipt['released_at']}.
CPU/GPUpeaks{receipt['CPU_peak_C']}/{receipt['GPU_peak_C']}C,CPUlimit100C.
Leases=[]/owner-waived-five-fds,ports=[];no waived-lock or port claim.
Strong{v['strong_sha256']};release{v['release_sha256']}.
Two local method1failures are retained:the wrong-selector mutant captured
the previous loop Boolean;corrected before freeze,with no GPU/model work.
213CPUrefusals/19fresh-state refusals and24unchanged ownership helpers pass.
No current owned job or future grant. Next:automatic shared normal delivery
with exact numerical bodies and an actual automatic-caller/image gate.
'''
(dest/'IQ2-GLOBAL32-MODEL8K-R589.md').write_text(report)
road=R/'docs/development/REFACTORING-ROADMAP-2026-10-14.md';s=road.read_text()
old='''              - [ ] Fresh actual-model images/launches/full outputs/native
                fallbacks and matched PP2048/TG128gate,including all global32
                integration overhead. No unchanged component retry or static
                promotion. NormalR584/MTPpause until actual model acceptance.
'''
new='''              - [x] R589actual-model gate:8commands/review0,148hashes,
                exact CPUreplay/two external scans;26frontiers/24full vectors.
                ON16Kprofile192global32earlycalls,384native tails/192late native
                calls;all other counts/geometries exact. Whole8KPP+0.078357%,
                both order pairs+0.099756/+0.056969%;both ONsamples above both
                OFF.8Kcell-0.041774%andopposed4K/8Kpairs retained. ARguard
                +0.050012%,unchanged dispatch,no causalARgain. Profilesworsen
                operator+3.236164ms/span+32.941929ms;all signed ledgers/residual0
                retained,no causal resource claim.213method/19freshrefusals,
                two local fixture1failures retained;no remote retry.
                [Full model decision](validation/qwen-iq2-global32-model8k-2026-10-30.json).
              - [ ] Deliver the accepted small global32benefit automatically
                through normal shared source/products,then actual normal
                caller/images/native guards. No arbitrary gain floor,fitted
                context cutoff,unchanged component/model retry or MTPresumption.
                NormalR584stays selected until that delivery gate passes.
'''
assert s.count(old)==1;road.write_text(s.replace(old,new))
progress=R/'docs/PROGRESS.md'
progress.write_text(f'''## 2026-10-30 — R589 IQ2 actual-model small benefit retained

All8original-model commands/review0,148hashes,exact unchanged CPUreplay and two
external scans pass. Same R588binary OFF/ON,canonical2048/TG128,C1AR/noMTP,
2/4/6/8K,ABBA withtwo warmups. WholePP1605.482966to1606.740967,+0.078357%;
both full-curve order pairs+0.099756/+0.056969%,both ONsamples above both OFF.
8Kcell-0.041774%and opposed4K/8Kpairs stay. ARguard27.766875to27.780762,
unchanged dispatch,not a causalARgain.26frontiers/24full128-IDvectors match.

Actual16Kprofiles verify192candidate early calls,384native tails/192late native
calls perprofile and unchanged other geometry. Diagnostic operator+3.236164ms/
span+32.941929ms go the other way;complete signed ledgers/residual0 retained.
No causal bandwidth/occupancy claim or preferred-sign rerun.213method and19
fresh-state refusals pass;two earlier local fixture1failures stay,none admitted.

Strong{v['strong_sha256']};release{v['release_sha256']}.
CPU/GPU{receipt['CPU_peak_C']}/{receipt['GPU_peak_C']}C,CPU100C;leases=[]underwaiver,
ports=[];no ownGPU job/future grant. The small benefit is accepted for automatic
normal delivery,not yet the normal selected artifact. R584andMTPpause stay.
[All cells/samples/profile counterevidence](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/IQ2-GLOBAL32-MODEL8K-R589.md).

'''+progress.read_text())
coord=R/'docs/COORDINATION.md'
coord.write_text(f'''## 2026-10-30 — R589 FINE, original-IQ2 actual-model scope released

Plan{want};all8commands/frozen review/driver0.148hashes,exact localCPUreplay
and two external scans pass;scans precede the GPU-masked local replay.
Strong{v['strong_sha256']};release{v['release_sha256']}.
Released{receipt['released_at']};own PID/start/groups absent,KFDempty,
modelstat unchanged,registrytail matches. Leases=[]/owner-waived-five-fds,
ports=[];no waived-lock or port check claimed. CPU/GPUpeaks
{receipt['CPU_peak_C']}/{receipt['GPU_peak_C']}C,CPUlimit100C.
No owned GPUjob/FD/lease/waiter/reservation/future grant. New scopes still need
fresh live checks. NormalR584stays selected pending global32automatic delivery;
MTPpaused. No remote build/install/tuning/model mutation or foreign cleanup.

'''+coord.read_text())
intro='''The [original-IQ2 global32 model comparison](docs/development/validation/qwen-iq2-global32-model8k-2026-10-30.json)
retains a small complete8Kprefill benefit(+0.078357%,both ABBAorder pairs
positive),with the8Kcell loss and adverse diagnostic profile kept visible.
All commands,full outputs,actual early/late dispatch,148hashes and independent
replay/retirement pass. Automatic normal delivery is next;R584 stays selected
and MTP paused. Earlier checkpoint paragraphs retain their recorded scope.

'''
root_readme=R/'README.md';s=root_readme.read_text();anchor='# Synapse LIE\n\n';assert s.count(anchor)==1;root_readme.write_text(s.replace(anchor,anchor+intro,1))
bench=dest/'README.md';s=bench.read_text();bench.write_text('''<!-- SPDX-License-Identifier: MIT -->

[Global32 actual-model R589](IQ2-GLOBAL32-MODEL8K-R589.md)passes8commands/review,
148hashes/exact CPUreplay/two external scans. Whole8KPP+0.078357%,both order
pairs positive;8Kcell-0.041774%and adverse diagnostic profiles remain. All
24full vectors,early192global32/native tail/late fallback and other geometry
pass. Small benefit accepted for automatic normal delivery;R584stillselected,
MTPpaused,no causalAR/resource or all-cell noninferiority claim.

'''+s.removeprefix('<!-- SPDX-License-Identifier: MIT -->\n\n'))
provenance=R/'third_party/gufo/qwen-iq2-weight-address.json';s=read(provenance)
s['GPU_model_qualification']=dict(receipt=str(receipt_path.relative_to(R)),sha256=sha(receipt_path),
    actual_early_global32_and_native_tails_late_fallback_verified=True,
    full_outputs_and_selected_whole_images_passed=True,accepted_for_normal_prefill_delivery=True,
    automatic_normal_delivery_accepted=False,model_selected=False)
write(provenance,s)
current=read(E/'CURRENT.json');assert current['selected_normal_build']['build_root']==receipt['selected_normal_build']
current['r589']=dict(status=decision['state'],receipt=str(receipt_path.relative_to(R)),sha256=sha(receipt_path),
    GPU_used=True,normal_selected_artifact_changed=False,accepted_for_normal_prefill_delivery=True,
    automatic_normal_delivery_accepted=False,aggregate_PP_delta_percent=whole['PP']['delta_percent'])
current['active_gpu_window']=None;current['active_runtime']=None;current['owned_gpu_work_remaining']=False
current['latest_release']=dict(label=plan['label'],plan_sha256=want,strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'])
current['next']='Prepare accepted global32automatic normal source/CPU/ISA/product delivery,then actual automatic-caller/image gate. No unchanged component/model retry.'
current['next_action']='Retain the small positive and every8K/profile counterexample;preserve exact arithmetic,normal supported scope/native fallbacks and shared C17owner. R584until automatic delivery passes;MTPpaused.'
current['next_available_safe_action']='Local GPU-masked automatic global32delivery preparation based on the exact R588/R589qualified body and current selected R584composition.'
current['goal_complete']=False;write(E/'CURRENT.json',current)
# Retain exact new-method and result bytes without whitespace normalization.
sources={str(p.relative_to(R)):dict(sha256=sha(p),base64=base64.b64encode(p.read_bytes()).decode())for p in sorted(H.glob('*.py'))}
logs={str(p.relative_to(R)):dict(sha256=sha(p),base64=base64.b64encode(p.read_bytes()).decode())for p in sorted(H.rglob('*.log'))}
write(H/'result-sources.raw.json',dict(SPDX_License_Identifier='MIT',files=sources))
write(H/'result-logs.raw.json',dict(SPDX_License_Identifier='MIT',files=logs))
print(json.dumps(dict(passed=True,decision=decision['state'],aggregate=whole,pair_delta_percent=pair_changes,
    CPU_peak_C=receipt['CPU_peak_C'],GPU_peak_C=receipt['GPU_peak_C'],normal_selected_changed=False)),flush=True)
