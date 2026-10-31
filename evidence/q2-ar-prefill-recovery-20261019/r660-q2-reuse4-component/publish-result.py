# SPDX-License-Identifier: MIT
"""Publish the actual reuse-aware operator result with every timing sign."""
import copy,csv,hashlib,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json')
q=read(root/'independent-review.json');strong=read(root/'strong-closure.json');release=read(root/'release.json')
replay=read(H/'independent-exact-CPU-replay.json');driver=read(H/'actual-window-driver-result.json')
assert all(x['passed']for x in [v,q,strong,release,replay])and v['external_passed']
assert strong['independent_review_exit_code']==driver['actual_child_exit_code']==0
assert not driver['timeout']and driver['error']is None
assert replay['full_array_cpu_replay']==q and replay['saved_review_exactly_reproduced']
assert replay['saved_artifact_hashes_reverified_after_replay']
assert replay['artifact_hashes_verified']==v['artifact_hashes_verified']==len(strong['artifact_hashes'])==40
assert read(H/'replay-exit.json')['actual_exit_code']==0
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']
for field in ['source_sha256','analysis_source_sha256']:
    for name,want in p[field].items():assert sha(R/name)==want,name
component,=q['components'];assert component['changed_descriptor_graph_replays']==3
assert component['candidate_private_kernarg_bytes']==100 and component['explicit_descriptor_count_verified']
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
assert len(rows)==16 and sum(not row['warmup']for row in rows)==12
csv_path=D/'Q2-REUSE4-COMPONENT-R660-SAMPLES.csv'
with csv_path.open('w',newline='')as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
peaks={}
for file in root.glob('*.observations.json'):
    for row in read(file):
        for name,value in row['sensors'].items():
            if name.endswith('_input')and'temp'in name and type(value)is int:peaks[name]=max(peaks.get(name,value),value)
assert peaks['k10temp/temp1_input']<=100000
decision=dict(state='GPU_COMPONENT_QUALIFIED_MODEL_SCREEN_PENDING',
    favorable_distributions=[x['distribution']for x in summary if x['latency_delta_percent']<0],
    regressing_mean_distributions=[x['distribution']for x in summary if x['latency_delta_percent']>0],
    all_pairs_and_both_orders_favorable=[x['distribution']for x in summary if x['faster_pairs']==6 and all(c['latency_delta_percent']<0 for c in x['orders'].values())],
    opposite_order_signs=[x['distribution']for x in summary if x['orders']['AB']['latency_delta_percent']*x['orders']['BA']['latency_delta_percent']<0],
    retain_favorable_and_contrary_evidence=True,normal_model_admission=False,minimum_gain_threshold=None,
    context_or_routing_cutoff_fitted=False,
    next_action='Wire this exact private instance through the shared ordinary-prefill owner for a matched original-model C1 PP2048/TG128 ABBA screen;retain uniform overhead and all phase/context counterevidence. Normal admission requires its own model qualification.',
    unchanged_component_retry_planned=False)
assert decision['all_pairs_and_both_orders_favorable']==['skewed']
assert decision['opposite_order_signs']==['uniform40']
v.update(exact_independent_CPU_replay_pending=False,actual_independent_CPU_replay_exit=0,
    exact_saved_review_reproduced=True,all_saved_hashes_reverified_after_replay=True,
    independent_replay_sha256=sha(H/'independent-exact-CPU-replay.json'))
put(H/'verification.json',v)
report='''<!-- SPDX-License-Identifier: MIT -->
# R660: actual descriptor-reuse Q2 GPU qualification and timing

Complete numerical/graph/image qualification passes. The skewed distribution
improves in every measured pair and both orders. Uniform40 has a slower mean
and opposing order signs; both outcomes remain published. The private instance
can proceed to a matched original-model screen. It is not a normal-model
promotion or a PP/TG result. Normal R654 remains selected; MTP stays paused.

## Complete operator, including selector overhead

| Distribution | Native ms | Reuse-aware ms | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
'''
for x in summary:report+=f"| {x['distribution']} | {x['control_ms']:.9f} | {x['candidate_ms']:.9f} | {x['latency_delta_percent']:+.6f}% | {x['faster_pairs']}/6 |\n"
report+='''
| Distribution | AB change | BA change |
|---|---:|---:|
'''
for x in summary:report+=f"| {x['distribution']} | {x['orders']['AB']['latency_delta_percent']:+.6f}% | {x['orders']['BA']['latency_delta_percent']:+.6f}% |\n"
report+='''
The protocol matches R658: two declared warmup pairs and six measured pairs
per distribution, three in each order, two equal conditioning calls and eight
complete eager operator calls per timed arm, including stream synchronization.
All descriptor reads/comparisons and coordinate selection are timed. Copies,
oracles, compression and image inspection are outside timing. Every sample is
retained; distributions are separate workloads, not repetitions to average.

[All 16 raw pairs and warmups](Q2-REUSE4-COMPONENT-R660-SAMPLES.csv).

Only the traversal policy changes. Read low16 expert IDs within each physical
group of at most four descriptors; use the group4 permutation when any expert
is repeated and native coordinates otherwise. M2560/logical K640/physical K768,
Q2_K/BM128/BN48/BK2/block256/wave32, original reconstruction, F32 accumulation,
inverse product and RN-half storage remain. No packing, weight mirror or loss
of precision. The current native control object is reused without rebuilding.

## Actual numerical, graph and image gates

One masked build-info, one complete GPU fixture, frozen independent reviewer
and original driver exit 0. All 33 full output-array pairs are bit-identical;
1,056 independent encoded FP64 witnesses, zero input, full guards/required
stores, sparse/nonpadded tails, misaligned output and 112 invalid calls pass.
The captured graph has exactly two distinct numerical nodes and one correct
dependency. Original 12 borrowed arguments and the typed 13th uint32 count are
checked; 100-byte private frame. Both complete actually loaded images match.

All three graph replays change activations AND the descriptor ordering at
unchanged addresses. The same 657-descriptor multiset is retained. Original
and reversed orders have 109 reuse groups / 56 native groups; sorting by token
tile then expert has 0 reuse groups / 165 native groups. These are checked input
properties, not hardware branch counters or cache-hit observations. Complete
outputs are verified after every replay. Original order is restored before
all timing pairs and final borrowed-input immutability checks.

After release, the independent GPU-masked CPU replay checks every remotely
retained full array and witness again, exactly reproduces the frozen review
and rehashes all 40 artifacts. The one raw-array archive remains remote; its
full hash is checked, not replaced by a witness-only comparison. Both external
scans find owned PID/start/groups absent, KFD empty, unchanged boot/model stat
and exact registry/strong/release links. Those scans precede CPU replay; no
extra post-replay scan or waived lock/port check is claimed.

R659's six CPU/sanitizer tests, 21,453,200 coordinates/mode, four wrong-map
mutants and 17+41+76 reader refusals precede execution. The R660 keeper passes
47 scope/frame/stage/failure controls, preserving 24 ownership helpers;
18 fresh-state controls pass. All 38 predecessor artifacts were freshly
rehashed before freeze. CPU method gates are distinct from real GPU evidence.

## Interpretation and next gate

The skewed benefit justifies a private original-model screen. The slower
uniform mean remains counterevidence; opposing orders do not prove uniform
noninferiority or a causal regression. No context cutoff, synthetic-pattern
label or minimum gain floor is fitted. R658 and R660 are separate matched
windows; their percentages do not establish a direct causal comparison
between the two candidates. No achieved bandwidth, occupancy, cache cause,
model-throughput estimate or decode improvement is inferred here.

Integrate this exact private image with the shared ordinary-prefill owner,
then compare original-model PP2048/chunk2048/TG128 C1 AR corpus walks under
a new frozen scope. Normal admission and full-context behavior remain open.
The larger 2300 PP / 37 ordinary-AR goals are not achieved by this operator result.

'''
report+=f"Driver {driver['elapsed_s']:.3f}s; independent full CPU replay {read(H/'replay-exit.json')['elapsed_s']:.3f}s. Sampled CPU/GPU peaks {peaks['k10temp/temp1_input']/1000:.3f}/{peaks['amdgpu/temp1_input']/1000:.3f} C; CPU bound 100 C.\n\n"
report+=f"Plan SHA256 `{sha(H/'window-plan.json')}`. Strong SHA256 `{v['strong_sha256']}`; release SHA256 `{v['release_sha256']}` at `{release['released_at']}`. Owner-waived leases=[]/ports=[]; no own GPU job/FD/lease/waiter/reservation/future grant remains.\n\n"
report+='''[Frozen scope](Q2-REUSE4-COMPONENT-R660-PLAN.md).
[Source/build/CPU checks](Q2-REUSE4-PREPARATION-R659.md).
[Bound result](../../../../../development/validation/qwen-q2-reuse4-component-r660-2026-10-31.json).
'''
doc=D/'Q2-REUSE4-COMPONENT-R660.md';doc.write_text(report)
result=dict(schema='lie.qwen.q2-reuse4-component-result.v1',passed=True,GPU_used=True,
    label=p['label'],plan_sha256=sha(H/'window-plan.json'),source_commit=p['source_commit'],
    source_has_frozen_uncommitted_qualification_updates=True,actual_driver_exit=0,actual_case_exits=[0],
    actual_independent_review_exit=0,actual_independent_CPU_replay_exit=0,summary=summary,decision=decision,
    complete_array_pairs=33,FP64_witnesses=1056,changed_input_graph_replays=3,changed_descriptor_graph_replays=3,
    descriptor_graph_groups=component['descriptor_graph_groups'],graph_dependency_edges=1,
    original_argument_prefix=12,candidate_arguments=13,candidate_private_frame_bytes=100,
    complete_loaded_image_roles=2,artifact_hashes_verified=40,raw_archives=q['raw_archives'],
    raw_arrays_copied_locally=False,all_frozen_bytes_and_full_outputs_CPU_replayed=True,
    model_inference=False,model_performance_measured=False,quality_assessed=False,normal_default_changed=False,
    selected_build='build/ssm-grid4-normal-r654',MTP_paused=True,CPU_limit_C=100,observed_peaks_mC=peaks,
    CPU_replay_peaks_mC=replay['CPU_peaks_mC'],driver_elapsed_s=driver['elapsed_s'],
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],
    external_scans=2,external_scans_precede_CPU_replay=True,leases=[],ports=[],lease_policy='owner-waived-five-fds',
    waived_checks_claimed=False,performance_files_sha256={str(f.relative_to(R)):sha(f)for f in [doc,csv_path]},
    verification_sha256=sha(H/'verification.json'),replay_sha256=sha(H/'independent-exact-CPU-replay.json'),
    future_grant=False,goal_complete=False)
target=R/'docs/development/validation/qwen-q2-reuse4-component-r660-2026-10-31.json'
put(target,result);put(H/'result.json',result);put(H/'decision.json',decision)
state_path=H.parent/'CURRENT.json';raw=state_path.read_bytes()
head=subprocess.check_output(['git','show','HEAD:'+str(state_path.relative_to(R))],cwd=R)
assert raw==head
state=json.loads(raw)
assert state['selected_build']==result['selected_build']and not state['owned_gpu_work_remaining']
for row in state['selected_normal_build']['binaries'].values():assert sha(R/row['path'])==row['sha256']
keys=['selected','latest_completed_block','latest_release','latest_remote_window','next','next_CPU_action','r658','r659','r660']
put(H/'campaign-state-before-R660.json',dict(source_commit=p['source_commit'],sha256=hashlib.sha256(raw).hexdigest(),
    fields={k:state.get(k)for k in keys}))
state['selected']='R654 automatic shared HC/SSM delivery, qualified by R655;R648 retained. Private R660 Q2 model screen is pending.'
latest=dict(label=p['label'],plan_sha256=result['plan_sha256'],strong_sha256=v['strong_sha256'],
    release_sha256=v['release_sha256'],released_at=release['released_at'],passed=True,actual_exit_code=0,
    artifact_hashes_verified=40,external_retirement_passed=True,exact_CPU_replay=True,leases=[],ports=[],future_grant=False)
state['latest_release']=latest;state['latest_remote_window']=copy.deepcopy(latest)
state['latest_completed_block']='R660 complete reuse-aware Q2 GPU operator:33full arrays/1056FP64/3changed-descriptor graphs/40hashes/replay;skew-1.424602% all6pairs,uniform+0.181066% opposing orders;private model screen pending.'
state['next']=state['next_CPU_action']=decision['next_action']
state['r658']['subsequent_followups']=['r659','r660']
for index,file in [('r659',R/'docs/development/validation/qwen-q2-reuse4-preparation-r659-2026-10-31.json'),('r660',target)]:
    state[index]=dict(receipt=str(file.relative_to(R)),receipt_sha256=sha(file),
        status='CLOSED_VERIFIED_IN_DECLARED_SCOPE',scope_is_receipt_not_whole_goal=True)
assert state['active_runtime']is None and state['active_gpu_window']is None and not state['goal_achieved']
tmp=state_path.with_name('CURRENT-R660.tmp');put(tmp,state);tmp.replace(state_path)
put(H/'campaign-state-reconciliation.json',dict(passed=True,previous_sha256=hashlib.sha256(raw).hexdigest(),
    current_sha256=sha(state_path),selection_unchanged=True,latest_release_bound_to_R660=True,
    model_promotion_claimed=False,prior_fields_retained='campaign-state-before-R660.json',changed_top_level_keys=keys))
print(json.dumps(dict(passed=True,GPU_used=True,summary=summary,artifact_hashes_verified=40,
    exact_CPU_replay=True,normal_default_changed=False,strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'])))
