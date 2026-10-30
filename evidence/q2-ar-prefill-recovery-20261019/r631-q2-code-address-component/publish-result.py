# SPDX-License-Identifier: MIT
"""Publish actual complete-operator results, order strata and all raw timings."""
import csv,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json')
q=read(root/'independent-review.json');s=read(root/'strong-closure.json');release=read(root/'release.json')
replay=read(H/'independent-exact-CPU-replay.json');driver=read(H/'actual-window-driver-result.json')
assert v['passed']and v['external_passed']and s['passed']and release['passed']and q['passed']
assert s['independent_review_exit_code']==driver['actual_child_exit_code']==0
assert not driver['timeout']and driver['error']is None
assert replay['passed']and replay['saved_review_exactly_reproduced']and replay['saved_artifact_hashes_reverified_after_replay']
assert replay['full_array_cpu_replay']==q and replay['artifact_hashes_verified']==v['artifact_hashes_verified']==62
assert read(H/'replay-exit.json')['actual_exit_code']==0
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']
for name,want in p['source_sha256'].items():assert sha(R/name)==want,name
for name,want in p['analysis_source_sha256'].items():assert sha(R/name)==want,name
rows=[];summary=[]
for component in q['components']:
    for pattern,timing in component['timing'].items():
        distribution='uniform40'if pattern=='7'else'skewed'
        orders={order:dict(**cell,latency_delta_percent=100*(cell['candidate_ms']/cell['native_ms']-1))
            for order,cell in timing['order_strata'].items()}
        summary.append(dict(operator=component['operator'],reference=component['reference'],distribution=distribution,
            control_ms=timing['native_ms'],candidate_ms=timing['candidate_ms'],
            latency_delta_percent=timing['latency_delta_percent'],faster_pairs=timing['favorable_pairs'],
            measured_pairs=6,orders=orders))
        for sample in timing['samples']:
            rows.append(dict(operator=component['operator'],reference=component['reference'],distribution=distribution,
                round=sample['sample'],warmup=sample['warmup'],order=sample['order'],case=sample['case'],
                control_ms=sample['native_ms'],candidate_ms=sample['candidate_ms'],
                latency_delta_percent=100*(sample['candidate_ms']/sample['native_ms']-1),
                calls_per_arm=sample['repeats'],conditioning_calls=sample['conditioning_calls'],timing_scope=sample['route']))
assert len(rows)==32 and sum(not x['warmup']for x in rows)==24
csv_path=D/'Q2-CODE-ADDRESS-COMPONENT-R631-SAMPLES.csv'
with csv_path.open('w',newline='')as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
peaks={}
for file in root.glob('*.observations.json'):
    for sample in read(file):
        for name,value in sample['sensors'].items():
            if name.endswith('_input')and'temp'in name and type(value)is int:
                peaks[name]=max(peaks.get(name,value),value)
assert peaks['k10temp/temp1_input']<=100000
global_rows=[x for x in summary if x['operator']=='q2-code-global32']
buffer_rows=[x for x in summary if x['operator']=='q2-code-buffer128']
assert all(x['latency_delta_percent']<0 and x['faster_pairs']==3 for x in global_rows)
assert all(x['latency_delta_percent']>0 and x['faster_pairs']==2 for x in buffer_rows)
assert all(x['orders']['AB']['latency_delta_percent']*x['orders']['BA']['latency_delta_percent']<0 for x in summary)
v.update(exact_independent_CPU_replay_pending=False,actual_independent_CPU_replay_exit=0,
    exact_saved_review_reproduced=True,all_saved_hashes_reverified_after_replay=True,
    independent_replay_sha256=sha(H/'independent-exact-CPU-replay.json'))
(H/'verification.json').write_text(json.dumps(v,indent=2)+'\n')
report='''<!-- SPDX-License-Identifier: MIT -->
# R631: actual original Q2 code-address GPU comparison

Both complete numerical comparisons pass. Retain the small favorable global32
means for a real-model screen, with the opposing order strata below. Buffer128
is slower in both distributions and stays private OFF. Neither instance is
promoted into the normal model by this isolated operator result.

The first comparison is native original Q2 versus global32 relative offsets.
The second compares that global32 instance directly with buffer128; its control
is **global32**, not the native kernel. Both reuse the exact R630 numerical
objects and the complete encoded-Q2 fixture, with the existing stricter graph
dependency checks enabled. M2560/logical K640/physical K768, original Q2_K,
BM128/BN48/BK2, eight wave32/256 threads. No packing, mirror, precision narrowing,
coefficient change, model inference, decode timing or task-quality claim.

## Complete-operator timing

| Candidate | Reference | Distribution | Control ms | Candidate ms | Latency change | Faster pairs |
|---|---|---|---:|---:|---:|---:|
'''
for row in summary:
    report+=f"| {row['operator'].removeprefix('q2-code-')} | {row['reference']} | {row['distribution']} | {row['control_ms']:.9f} | {row['candidate_ms']:.9f} | {row['latency_delta_percent']:+.6f}% | {row['faster_pairs']}/6 |\n"
report+='''
Each distribution retains two declared warmup pairs plus six measured,
alternating AB/BA pairs. Each arm has two equal conditioning calls and eight
complete eager calls, followed by stream synchronization. Wall time charges
enqueue/synchronization; array copies, oracles, compression, graph and loaded-
module inspection are outside timing. All 32 pairs remain, including warmups;
no slow or unfavorable sample is discarded.

[Every raw pair](Q2-CODE-ADDRESS-COMPONENT-R631-SAMPLES.csv).

| Candidate | Distribution | AB latency change | BA latency change |
|---|---|---:|---:|
'''
for row in summary:
    report+=f"| {row['operator'].removeprefix('q2-code-')} | {row['distribution']} | {row['orders']['AB']['latency_delta_percent']:+.6f}% | {row['orders']['BA']['latency_delta_percent']:+.6f}% |\n"
report+='''
Global32 improves both aggregate means, but only 3/6 pairs in each distribution;
both order strata change sign. This does not establish a stable general speedup.
Keep the favorable means and test the original-model caller before a default
decision. No minimum-gain floor or fitted context/routing cutoff is applied.
Buffer128 loses both means, with only 2/6 faster pairs per distribution, so no
unchanged model retry of that instance is justified. These are instance results,
not a permanent veto of address or buffer algorithms.

## Actual qualification and release

Both GPU fixtures, both masked preflights, frozen independent review and driver
exit 0. All 66 complete output-array pairs are bit-identical; 2,112 independent
encoded FP64 witnesses, six changed-input graph replays, 224 refused invalid
calls, four bound function roles (three distinct entries) with all 12 borrowed arguments and two
exact dependency edges pass. Four complete loaded-image roles bind three
distinct numerical objects; the shared global32 object is checked in each case.
Every array and image is checked by the frozen reader, then an independent
GPU-masked CPU replay exactly reproduces the full saved result and rehashes
all 62 artifacts after replay. No model PP/TG is inferred from milliseconds.

The raw gzip arrays remain remotely retained and hash-verified; no second local
raw-array copy is claimed. Both external scans find owned PID/start/groups and
KFD empty, model metadata and boot unchanged, and exact registry/strong/release
links. External scans precede CPU replay; no later scan is claimed.
Leases=[]/ports=[] are owner-waived; no waived operation is claimed.

The copied CPU freeze test initially names R623 instead of the already-correct
R628 predecessor. Its actual failure/source is retained; correcting only that
test binding passes 17 fresh-state refusal controls. The keeper passes 49 scope/
stage/frame controls and preserves all 24 ownership helpers. The new reader
passes 48 controls plus 76 inherited array/FP64/argument/timing controls. These
CPU records are distinct from the actual GPU execution above.

'''
report+=f"Driver {driver['elapsed_s']:.3f}s; post-release CPU replay {read(H/'replay-exit.json')['elapsed_s']:.3f}s. "
report+=f"Sampled CPU/GPU peaks {peaks['k10temp/temp1_input']/1000:.3f}/{peaks['amdgpu/temp1_input']/1000:.3f} C, CPU limit 100 C.\n\n"
report+=f"Strong SHA256 `{v['strong_sha256']}`; release SHA256 `{v['release_sha256']}`. Released `{release['released_at']}`. No own GPU/CPU job, lease, waiter, reservation or future grant remains.\n\n"
report+='''## Next gate

Prepare one shared-core original-Q2 C1 AR/noMTP PP2048/chunk2048/TG128 2K–8K
comparison of global32, verifying actual dispatch, loaded-module residency,
all outputs and the unchanged ordinary-AR guard. Keep the normal R627 product
selected until that evidence supports a decision. Buffer128 stays private OFF.
No unchanged GPU component retry or arbitrary context cutoff is planned.

[Actual result receipt](../../../../../development/validation/qwen-q2-code-address-component-r631-2026-10-30.json).
[Original preparation and corrected width hypothesis](Q2-CODE-ADDRESS-PREPARATION-R630.md).
'''
doc=D/'Q2-CODE-ADDRESS-COMPONENT-R631.md';doc.write_text(report)
result=dict(schema='lie.qwen.q2-code-address-component-result.v1',passed=True,GPU_used=True,
    plan_sha256=sha(H/'window-plan.json'),label=p['label'],source_commit=p['source_commit'],
    source_has_frozen_uncommitted_qualification_updates=True,actual_driver_exit=0,actual_case_exits=[0,0],
    actual_independent_review_exit=0,actual_independent_CPU_replay_exit=0,summary=summary,
    complete_array_pairs=66,FP64_witnesses=2112,changed_input_graph_replays=6,
    graph_dependency_edges=2,actual_graph_arguments_per_function=12,complete_loaded_image_roles=4,
    artifact_hashes_verified=62,raw_archives=q['raw_archives'],raw_arrays_copied_locally=False,
    all_frozen_bytes_and_full_outputs_CPU_replayed=True,all_hashes_reverified_after_replay=True,
    decision=dict(global32='Retain both favorable aggregate means, with opposing orders; real-model screen next, no default promotion.',
        buffer128='Slower in both distributions; private OFF, no unchanged model retry.',
        minimum_gain_threshold=None,context_or_routing_cutoff_fitted=False),
    model_inference=False,model_performance_measured=False,quality_assessed=False,
    normal_default_changed=False,selected_build='build/q2-ssm-lds-layout-normal-r627',
    MTP_paused=True,CPU_limit_C=100,observed_peaks_mC=peaks,CPU_replay_peaks_mC=replay['CPU_peaks_mC'],
    driver_elapsed_s=driver['elapsed_s'],strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
    released_at=release['released_at'],external_scans=2,external_scans_precede_CPU_replay=True,
    lease_policy='owner-waived-five-fds',leases=[],ports=[],waived_checks_claimed=False,
    performance_files_sha256={str(path.relative_to(R)):sha(path)for path in (doc,csv_path)},
    verification_sha256=sha(H/'verification.json'),replay_sha256=sha(H/'independent-exact-CPU-replay.json'),
    future_grant=False)
target=R/'docs/development/validation/qwen-q2-code-address-component-r631-2026-10-30.json'
target.write_text(json.dumps(result,indent=2)+'\n');(H/'result.json').write_text(json.dumps(result,indent=2)+'\n')
state_path=H.parent/'CURRENT.json';state=read(state_path)
assert state['selected_build']==result['selected_build']
if state['latest_release']['label']!=p['label']:
    state['previous_latest_release_before_R631']=state['latest_release']
state['latest_release']=dict(label=p['label'],plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],
    release_sha256=v['release_sha256'],workload_passed=True,independent_retirement_verified=True,
    actual_launch_exit=0,external_passed=True,released_at=release['released_at'],status='GPU_COMPONENT_QUALIFIED')
state['r631']=dict(status='GPU_COMPONENT_QUALIFIED_GLOBAL32_MODEL_PENDING_BUFFER_OFF',GPU_used=True,
    receipt=str(target.relative_to(R)),receipt_sha256=sha(target),normal_default_changed=False)
state['r630']['actual_GPU_followup']='r631'
state['r630']['current_GPU_qualification_status']='QUALIFIED_COMPONENT_ONLY'
state['r630']['current_model_qualification_complete']=False
state['active_runtime']=None;state['active_gpu_window']=None;state['owned_gpu_work_remaining']=False
state['next_CPU_action']='Prepare the shared original-model C1 PP2048/chunk2048/TG128 2K–8K same-binary global32 Q2 screen with exact loaded-module residency and AR guard. Preserve favorable means and opposing component orders. Buffer128 remains private OFF; MTP paused.'
state_path.write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=True,summary=summary,artifact_hashes_verified=62,
    exact_CPU_replay=True,normal_default_changed=False,strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'])))
