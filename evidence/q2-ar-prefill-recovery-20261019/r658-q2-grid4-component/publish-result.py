# SPDX-License-Identifier: MIT
"""Publish complete matched operator evidence; keep both distribution signs."""
import copy,csv,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json')
q=read(root/'independent-review.json');s=read(root/'strong-closure.json');release=read(root/'release.json')
replay=read(H/'independent-exact-CPU-replay.json');driver=read(H/'actual-window-driver-result.json')
assert v['passed']and v['external_passed']and s['passed']and release['passed']and q['passed']
assert s['independent_review_exit_code']==driver['actual_child_exit_code']==0
assert not driver['timeout']and driver['error']is None
assert replay['passed']and replay['saved_review_exactly_reproduced']and replay['saved_artifact_hashes_reverified_after_replay']
assert replay['full_array_cpu_replay']==q and replay['artifact_hashes_verified']==v['artifact_hashes_verified']==38
assert read(H/'replay-exit.json')['actual_exit_code']==0
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']
for section in ['source_sha256','analysis_source_sha256']:
    for name,want in p[section].items():assert sha(R/name)==want,name
component,=q['components'];assert component['candidate_argument_count']==13
assert component['explicit_descriptor_count_verified'] and component['candidate_private_kernarg_bytes']==100
rows=[];summary=[]
for pattern,timing in component['timing'].items():
    distribution='uniform40'if pattern=='7'else'skewed'
    orders={order:dict(**cell,latency_delta_percent=100*(cell['candidate_ms']/cell['native_ms']-1))
        for order,cell in timing['order_strata'].items()}
    summary.append(dict(distribution=distribution,control_ms=timing['native_ms'],candidate_ms=timing['candidate_ms'],
        latency_delta_percent=timing['latency_delta_percent'],faster_pairs=timing['favorable_pairs'],measured_pairs=6,orders=orders))
    for sample in timing['samples']:
        rows.append(dict(distribution=distribution,round=sample['sample'],warmup=sample['warmup'],order=sample['order'],
            case=sample['case'],control_ms=sample['native_ms'],candidate_ms=sample['candidate_ms'],
            latency_delta_percent=100*(sample['candidate_ms']/sample['native_ms']-1),calls_per_arm=sample['repeats'],
            conditioning_calls=sample['conditioning_calls'],timing_scope=sample['route']))
assert len(rows)==16 and sum(not x['warmup']for x in rows)==12
csv_path=D/'Q2-GRID4-COMPONENT-R658-SAMPLES.csv'
with csv_path.open('w',newline='')as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
peaks={}
for file in root.glob('*.observations.json'):
    for observation in read(file):
        for name,value in observation['sensors'].items():
            if name.endswith('_input')and'temp'in name and type(value)is int:
                peaks[name]=max(peaks.get(name,value),value)
assert peaks['k10temp/temp1_input']<=100000
v.update(exact_independent_CPU_replay_pending=False,actual_independent_CPU_replay_exit=0,
    exact_saved_review_reproduced=True,all_saved_hashes_reverified_after_replay=True,
    independent_replay_sha256=sha(H/'independent-exact-CPU-replay.json'))
put(H/'verification.json',v)
decision=dict(state='GPU_COMPONENT_QUALIFIED_ROUTING_DEPENDENT',
    favorable_distributions=[x['distribution']for x in summary if x['latency_delta_percent']<0],
    regressing_distributions=[x['distribution']for x in summary if x['latency_delta_percent']>0],
    retain_favorable_evidence=True,global_normal_admission=False,
    minimum_gain_threshold=None,context_or_routing_cutoff_fitted=False,
    next_action='Investigate routing-aware operand reuse and retain the native route where no weight-panel reuse exists;qualify any new selector and complete operator before original-model PP/AR and normal admission.',
    unchanged_global_retry_planned=False)
report='''<!-- SPDX-License-Identifier: MIT -->
# R658: actual original-format Q2 grid traversal GPU comparison

Complete numerical qualification passes. The timing result depends on routing:
the candidate is slower for uniform40 and faster for the skewed distribution.
Retain both signs; the private instance is not promoted globally. Normal R654
remains selected. This is synthetic operator latency, not original-model PP/TG.

## Complete-operator timing

| Distribution | Native ms | Group4 ms | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
'''
for x in summary:report+=f"| {x['distribution']} | {x['control_ms']:.9f} | {x['candidate_ms']:.9f} | {x['latency_delta_percent']:+.6f}% | {x['faster_pairs']}/6 |\n"
report+='''
Each distribution retains two declared warmup pairs plus six measured AB/BA
pairs. Both arms have two equal conditioning calls and eight eager complete
operator calls per timing, including stream synchronization. Copies, numerical
oracles, compression and loaded-image inspection are outside timing. Every
sample is retained; the two distributions are separate work, not repetitions.

| Distribution | AB latency change | BA latency change |
|---|---:|---:|
'''
for x in summary:report+=f"| {x['distribution']} | {x['orders']['AB']['latency_delta_percent']:+.6f}% | {x['orders']['BA']['latency_delta_percent']:+.6f}% |\n"
report+='''
[All 16 raw pairs, including warmups](Q2-GRID4-COMPONENT-R658-SAMPLES.csv).

Only the feature/descriptor coordinate traversal changes. Original Q2_K,
M2560/logical K640/physical K768, BM128/BN48/BK2, block256/wave32, reconstruction,
F32 accumulation, inverse product and RN-half output remain. No new mirror,
packing, precision reduction or model-format change. The exact R657 numerical
objects are reused; both complete selected images are checked at runtime.

## Actual gates

One GPU fixture, masked preflight, frozen independent reviewer and original
driver exit 0. All 33 complete output-array pairs are bit-identical; 1,056
independent encoded FP64 witnesses, full guards/required stores/zero input,
sparse and nonpadded descriptors, three changed-input graph replays, 112
invalid-call refusals and the exact graph dependency edge pass. Every original
12-argument value is checked, together with the candidate's typed uint32
13th argument and 100-byte private frame. Both actual loaded images match in full.

The independent GPU-masked CPU replay checks every complete remotely retained
array again, exactly reproduces the frozen review and rehashes all 38 artifacts
after replay. No second local raw-array copy is claimed. Both external scans
find owned PID/start/groups absent, KFD empty, unchanged boot/model metadata
and exact registry/strong/release links. Scans precede CPU replay; no extra
post-replay scan or waived port/lock check is claimed.

The reader passes 41 new and 76 inherited array/FP64/argument/timing refusal
controls. The exercised keeper passes 47 scope/stage/frame/failure controls,
preserving all 24 ownership helpers, and 17 fresh-state controls. These CPU
checks are distinct from the actual GPU execution and full-array replay.

## Interpretation and next gate

The uniform regression prevents a global admission from this result. The
skewed benefit remains useful evidence for a routing-aware follow-up. No
context cutoff, synthetic-pattern label or minimum gain floor is fitted.
A selector must be based on actual operand-reuse state, preserve the original
native route where appropriate, and pass its own numerical/timing gate before
original-model PP/AR qualification. The present timing does not establish
cache hits, achieved bandwidth, occupancy or a hardware cause; no new profiler
trace or model-throughput estimate is claimed. MTP optimization stays paused.

The local campaign index was stale: its top-level selected build still named
R627 and its release stopped at R651. It is reconciled to the already-qualified
R654/R655 selection and this actual R658 release, with prior fields retained.
This is a metadata correction, not a new R658 model promotion or deployment.

'''
report+=f"Driver {driver['elapsed_s']:.3f}s; post-release full CPU replay {read(H/'replay-exit.json')['elapsed_s']:.3f}s. CPU/GPU sampled peaks {peaks['k10temp/temp1_input']/1000:.3f}/{peaks['amdgpu/temp1_input']/1000:.3f} C; CPU limit100 C.\n\n"
report+=f"Strong SHA256 `{v['strong_sha256']}`. Release SHA256 `{v['release_sha256']}` at `{release['released_at']}`. Owner-waived leases=[]/ports=[]; no own GPU job, FD, lease, waiter, reservation or future grant remains.\n\n"
report+='''[Frozen scope](Q2-GRID4-COMPONENT-R658-PLAN.md).
[Source, build and CPU checks](Q2-GRID4-PREPARATION-R657.md).
[Bound result](../../../../../development/validation/qwen-q2-grid4-component-r658-2026-10-31.json).
'''
doc=D/'Q2-GRID4-COMPONENT-R658.md';doc.write_text(report)
result=dict(schema='lie.qwen.q2-grid4-component-result.v1',passed=True,GPU_used=True,
    label=p['label'],plan_sha256=sha(H/'window-plan.json'),source_commit=p['source_commit'],
    source_has_frozen_uncommitted_qualification_updates=True,actual_driver_exit=0,actual_case_exits=[0],
    actual_independent_review_exit=0,actual_independent_CPU_replay_exit=0,
    summary=summary,decision=decision,complete_array_pairs=33,FP64_witnesses=1056,
    changed_input_graph_replays=3,graph_dependency_edges=1,original_argument_prefix=12,
    candidate_arguments=13,candidate_private_frame_bytes=100,complete_loaded_image_roles=2,
    artifact_hashes_verified=38,raw_archives=q['raw_archives'],raw_arrays_copied_locally=False,
    all_frozen_bytes_and_full_outputs_CPU_replayed=True,all_hashes_reverified_after_replay=True,
    model_inference=False,model_performance_measured=False,quality_assessed=False,
    normal_default_changed=False,selected_build='build/ssm-grid4-normal-r654',MTP_paused=True,
    CPU_limit_C=100,observed_peaks_mC=peaks,CPU_replay_peaks_mC=replay['CPU_peaks_mC'],
    driver_elapsed_s=driver['elapsed_s'],strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
    released_at=release['released_at'],external_scans=2,external_scans_precede_CPU_replay=True,
    leases=[],ports=[],lease_policy='owner-waived-five-fds',waived_checks_claimed=False,
    performance_files_sha256={str(f.relative_to(R)):sha(f)for f in [doc,csv_path]},
    verification_sha256=sha(H/'verification.json'),replay_sha256=sha(H/'independent-exact-CPU-replay.json'),
    future_grant=False,goal_complete=False)
target=R/'docs/development/validation/qwen-q2-grid4-component-r658-2026-10-31.json'
put(target,result);put(H/'result.json',result);put(H/'decision.json',decision)
# Reconcile the single campaign pointer to already-proven selection, never
# inventing a promotion from this operator test or silently dropping history.
state_path=H.parent/'CURRENT.json';raw=state_path.read_bytes()
head=subprocess.check_output(['git','show','HEAD:'+str(state_path.relative_to(R))],cwd=R)
assert raw==head,'Campaign state has unrelated uncommitted edits'
state=json.loads(raw);before={k:state.get(k)for k in ['selected','selected_build','selected_normal_build',
    'latest_completed_block','latest_release','latest_remote_window','next','next_CPU_action']}
put(H/'campaign-state-before-R658.json',dict(source_commit=p['source_commit'],sha256=hashlib.sha256(raw).hexdigest(),fields=before))
selected=read(H.parent/'r655-ssm-grid4-normal8k/decision.json')
assert selected['selected']=='R654' and selected['normal_delivery_GPU_verified']
build=read(H.parent/'r654-ssm-grid4-normal-preparation/build-receipt.json')
for binary in build['binaries'].values():assert sha(R/binary['path'])==binary['sha256']
normal=dict(build_root=selected['selected_build'],binaries=build['binaries'],hip_fatbin_sha256=build['shared_fatbin_sha256'],
    preparation='docs/development/validation/qwen-ssm-grid4-normal-preparation-r654-2026-10-31.json',
    qualification='docs/development/validation/qwen-ssm-grid4-normal8k-r655-2026-10-31.json',
    delivery_decision='evidence/q2-ar-prefill-recovery-20261019/r655-ssm-grid4-normal8k/decision.json',
    normal_GPU_delivery_measured_through=8192,fresh_normal_256K_curve=False,
    accepted_same_body_model_envelope_through=262144,
    full_256K_envelope_evidence='R647 HC and R653 SSM same-body complete comparisons;not a fresh normal R654256Kcurve.',
    ordinary_AR_dispatch_changed=False,all_context_PP_noninferiority_proven=False,all_context_AR_noninferiority_proven=False,
    HTTP_qualification_new=False,MTP_optimization_paused=True,
    root_build_policy={n:d for n,d in build['source_sha256'].items()if n.startswith(('cmake/','include/','src/','kernels/'))})
for name,want in normal['root_build_policy'].items():assert sha(R/name)==want
state['selected']='R654 automatic shared HC/SSM delivery, qualified by R655;R648 retained. R658 private Q2 is not admitted.'
state['selected_build']=selected['selected_build'];state['selected_normal_build']=normal
latest=dict(label=p['label'],plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],
    release_sha256=v['release_sha256'],released_at=release['released_at'],passed=True,actual_exit_code=0,
    artifact_hashes_verified=38,external_retirement_passed=True,exact_CPU_replay=True,leases=[],ports=[],future_grant=False)
state['latest_release']=latest;state['latest_remote_window']=copy.deepcopy(latest)
state['latest_completed_block']='R658 complete Q2 grid traversal GPU test:33full pairs/1056FP64/3graphs/38hashes/replay;uniform+2.397271%latency,skew-2.051434%;private routing-dependent follow-up.'
state['next']=decision['next_action'];state['next_CPU_action']=decision['next_action']
state['active_runtime']=None;state['active_gpu_window']=None;state['owned_gpu_work_remaining']=False;state['goal_achieved']=False
for index,path in [('r652','qwen-ssm-grid4-fixed-model8k-r652-2026-10-31.json'),
    ('r653','qwen-ssm-grid4-fixed-model256k-r653-2026-10-31.json'),
    ('r654','qwen-ssm-grid4-normal-preparation-r654-2026-10-31.json'),
    ('r655','qwen-ssm-grid4-normal8k-r655-2026-10-31.json'),
    ('r656','qwen-selected-kernel-intake-r656-2026-10-31.json'),
    ('r657','qwen-q2-grid4-preparation-r657-2026-10-31.json'),
    ('r658',target.name)]:
    file=R/'docs/development/validation'/path
    assert file.is_file()
    state[index]=dict(receipt=str(file.relative_to(R)),receipt_sha256=sha(file),
        status='CLOSED_VERIFIED_IN_DECLARED_SCOPE',scope_is_receipt_not_whole_goal=True)
state['r651']['subsequent_model_and_normal_followups']=['r652','r653','r654','r655']
temp=state_path.with_name('CURRENT-R658.tmp');put(temp,state);temp.replace(state_path)
put(H/'campaign-state-reconciliation.json',dict(passed=True,previous_sha256=hashlib.sha256(raw).hexdigest(),
    current_sha256=sha(state_path),selection_receipt=normal['qualification'],selection_decision_sha256=sha(H.parent/'r655-ssm-grid4-normal8k/decision.json'),
    selected_build_reconciled_to_already_qualified_R654=True,R658_model_promotion_claimed=False,
    latest_release_bound_to_R658=True,prior_fields_retained='campaign-state-before-R658.json'))
print(json.dumps(dict(passed=True,GPU_used=True,summary=summary,artifact_hashes_verified=38,
    exact_CPU_replay=True,normal_default_changed=False,strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'])))
