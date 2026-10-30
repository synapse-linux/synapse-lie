# SPDX-License-Identifier: MIT
"""Publish the actual complete-operator negative; never call it model throughput."""
import base64,csv,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def put(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json')
s=read(root/'strong-closure.json');release=read(root/'release.json');review=read(root/'independent-review.json')
ext=read(H/'external-check.json');replay=read(H/'remote-full-array-replay.json')
assert v['passed']and s['passed']and review['passed']and ext['passed']and replay['passed']
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']and release['future_grant']is False
assert len(s['artifact_hashes'])==v['artifact_hashes_verified']==32
assert replay['artifact_hashes_verified']==s['artifact_hashes']and replay['artifact_hashes_reverified_after_replay']
assert len(ext['scans'])==2 and all(not row['kfd']and not row['owned_pids']and not any(row['groups'].values())for row in ext['scans'])
for name,want in p['staged_sha256'].items():assert sha(R/p['local_inputs'][name])==want
for name,want in p['analysis_source_sha256'].items():assert sha(R/name)==want
for name,want in p['source_sha256'].items():assert sha(R/name)==want
q=review['case_results']['numerical'];t=q['timing'];pairs=t['pairs']
assert len(pairs)==8 and q['full_array_pairs']==22 and q['fp64_witness_pairs']==44
assert q['graph_replays']==3 and q['timed_complete_array_comparisons']==48
assert t['captured_graph']['actual_feature_grid_verified']==[64,128]
assert t['improving_pairs']==0
samples=[]
for row in pairs:
    a=row['native_ms']/row['calls'];b=row['candidate_ms']/row['calls']
    samples.append(dict(round=row['timing_round'],warmup=row['warmup'],first='candidate'if row['first']else'parent',
        complete_calls_per_arm=row['calls'],parent_ms_per_call=a,candidate_ms_per_call=b,latency_delta_percent=(b/a-1)*100))
with(D/'SSM-Q8-TILE128-COMPONENT-R608-SAMPLES.csv').open('w',newline='')as out:
    w=csv.DictWriter(out,fieldnames=list(samples[0]),lineterminator='\n');w.writeheader();w.writerows(samples)
strata=[]
for first in(0,1):
    rows=[x for x in pairs if not x['warmup']and x['first']==first]
    a=sum(x['native_ms']for x in rows)/9;b=sum(x['candidate_ms']for x in rows)/9
    strata.append(dict(first='candidate'if first else'parent',pairs=len(rows),parent_ms_per_call=a,candidate_ms_per_call=b,latency_delta_percent=(b/a-1)*100))
peaks={}
for path in root.glob('*.observations.json'):
    for row in read(path):
        for key,value in row.get('sensors',{}).items():
            if key.endswith('temp1_input'):peaks[key]=max(peaks.get(key,-100000),int(value))
build=read(H/'build-result.json');assert sha(R/build['object']['path'])==build['object']['sha256']
for x in read(R/'docs/development/validation/qwen-ssm-q8-tile128-preparation-2026-10-30.json')['selected_builds'].values():assert sha(R/x['path'])==x['sha256']
result=dict(schema='lie.qwen.ssm-q8-tile128-component.v1',passed=True,actual_GPU_test=True,
    actual_fixture_exit=0,frozen_independent_review_exit=0,actual_driver_exit=0,
    run=p['label'],plan_sha256=sha(H/'window-plan.json'),numerical_object=build['object'],
    numerical_object_recompiled=False,binary=build['binary'],loaded_complete_module=build['image'],
    actual_parent_and_candidate_symbols_verified=True,full_array_pairs=22,FP64_witness_pairs=44,
    changed_input_graph_replays=3,timed_complete_array_comparisons=48,negative_array_controls=q['negative_controls'],
    graph_contract=t['captured_graph'],timing=t,order_strata=strata,
    measured_pairs=6,warmup_pairs=2,conditioning=t['conditioning'],
    decision='Current-buffer128x128 complete operator is slower in all six measured pairs and both order strata;privateOFF. Keep R584. No unchanged model retry or fitted context cutoff.',
    selected='R584',normal_default_changed=False,MTP_paused=True,model_inference=False,
    model_throughput_assessed=False,task_quality_assessed=False,new_precision_narrowing=False,
    CPU_CTests=9,method_negative_controls=60,fresh_state_negative_controls=20,
    artifact_hashes_verified=32,local_artifact_hashes_verified=31,
    exact_saved_CPU_replay_remote=True,raw_full_arrays_retained_remote=True,
    raw_full_arrays_collected_locally=False,external_two_scans_passed=True,
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],
    CPU_peak_C=peaks['k10temp/temp1_input']/1000,GPU_peak_C=peaks['amdgpu/temp1_input']/1000,
    CPU_limit_C=100,leases=[],lease_policy='owner-waived-five-fds',ports=[],waived_checks_claimed=False,
    owned_GPU_work_remaining=False,future_grant=False,goal_complete=False,
    previous_goal_turn_classification='progress:private R607 implemented,built,CPU/sanitizer/negative-HIP tests and full native ELF/resource audit committed f02c1757b',
    current_goal_turn_classification='progress:immutableR607linked,9CPU/60method/20fresh-state gates,actual complete GPU arrays/graphs/timing,32hash/exact CPU replay/strong/release/two external scans',
    next='Do not retry this tile unchanged on the model. Preserve BM256/BN128 reuse. Audit selectedSSM operand load/stage instruction deficits and retained SSM alternatives against R606/R608 before choosing one materially different traffic or issue axis. Broader P01/P05,target2300PP/37AR,E/F remain open.')
put(H/'result.json',result)
receipt=R/'docs/development/validation/qwen-ssm-q8-tile128-component-2026-10-30.json';put(receipt,result)
rows='\n'.join('| '+str(x['round'])+' | '+('warmup'if x['warmup']else'measured')+' | '+x['first']+' | '+f"{x['parent_ms_per_call']:.6f} | {x['candidate_ms_per_call']:.6f} | {x['latency_delta_percent']:+.3f}% |"for x in samples)
text=f"""<!-- SPDX-License-Identifier: MIT -->
# Current-buffer SSM128x128 complete GPU result — R608

The actual complete-operator GPU correctness gate passes. The candidate is
slower in every measured pair and stays private OFF. R584 remains selected;
MTP stays paused. This is an operator measurement, not model PP/TG or task quality.

| Complete projection plus convolution boundary | Parent ms/call | Candidate ms/call | Latency change |
|---|---:|---:|---:|
| M16384/K2560,2048input rows | {t['native_ms_per_call']:.9f} | {t['candidate_ms_per_call']:.9f} | {t['latency_delta_pct']:+.6f}% |

Eight alternating rounds contain two declared warmups and six measured pairs.
Each arm executes three complete operators on distinct weight banks after equal
24-call conditioning. Events exclude copies, graph construction, oracles and
archive writes. Both order strata regress;no threshold or slow-sample exclusion
is used. The actual captured projection grids are16x64and16x128,with the same
256threads and complete160byte argument frame.

| Round | Status | First arm | Parent ms/call | Candidate ms/call | Latency change |
|---:|---|---|---:|---:|---:|
{rows}

[Every timing sample](SSM-Q8-TILE128-COMPONENT-R608-SAMPLES.csv).

## Numerical, graph and artifact evidence

The exact R607 numerical object is linked without recompilation. All26functions
of its actual loaded module match the frozen complete image. The native buffer
parent and candidate bind to their expected symbols,actual grids,all argument
values and dependency edges. The new row-grid reader verifies actual geometry
before sharing the old ABI oracle;retained graph logs are not rewritten.

Eleven eager/tail/replay cases compare22complete output-array pairs with44FP64
witness pairs,guards and required stores;three changed-input graph replays pass.
All22one-bit array defects are rejected. Eight timed rounds also compare48full
array pairs to retained references. Three actual graphs bind16nodes/13edges/
152argument values. The original full-array/FP64/timing helpers remain literal.
Nine CPU CTest groups,60method negatives and20fresh-state negatives pass.

Original Q8_0 codes/scales,F16 reconstruction,K16/F32 arithmetic and full
convolution/history/tail handling remain. No quantization or model change occurs.
The smaller tile's224reserved VGPR/36KiB LDS do not establish useful occupancy.
Its doubled activation instruction payload was charged before testing. That is
compatible with the observed loss,but without per-kernel closure/counters it
is not a proven physical-DRAM or timing-cause attribution. No hardware ceiling
or fitted context selector follows. No unchanged model retry is scheduled.

## Closure and scope

Fixture,masked preflight,frozen independent review and driver all exit0.
All32artifact hashes verify,including a separate exact saved CPU replay on .157
after two external retirement scans.31small artifacts are collected locally;
the original full-array archive stays remotely with its SHA. No local full-array
copy is claimed. Scans find owned PID/start/groups absent,KFD empty,unchanged
model metadata and exact boot/registry/strong/release links. They precede CPU
replay;no later scan or present remote-idle claim is implied.

Remote CPU/GPU peaks{result['CPU_peak_C']:.3f}/{result['GPU_peak_C']:.3f}C,CPUlimit100C.
Locks/ports are owner-waived and none are claimed checked. No remote build,
install,tuning,model payload hash,conversion,foreign cleanup or future grant.
Both selected bench/server hashes remain unchanged. No owned GPU job remains.

Strong`{v['strong_sha256']}`;release`{v['release_sha256']}`.
[Result receipt](../../../../../development/validation/qwen-ssm-q8-tile128-component-2026-10-30.json).
"""
(D/'SSM-Q8-TILE128-COMPONENT-R608.md').write_text(text)
state=H.parent/'CURRENT.json';x=read(state)
x['r608']=dict(receipt=str(receipt.relative_to(R)),actual_GPU_test=True,passed=True,
    numerical_gate=True,latency_change_percent=t['latency_delta_pct'],decision='all six pairs slower;privateOFF',normal_default_changed=False)
x['previous_goal_turn_classification']=result['previous_goal_turn_classification'];x['current_goal_turn_classification']=result['current_goal_turn_classification']
for k in('active_gpu_window','active_runtime'):x[k]=None
last=dict(label=p['label'],plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],passed=True,external_passed=True,exact_CPU_replay=True,artifact_hashes_verified=32,future_grant=False)
for k in('latest_release','latest_actual_release','latest_remote_window','latest_window'):x[k]=last
for k in('last_completed_block','latest_completed_block'):x[k]='R608actual complete SSM128x128 GPU qualification;negative timing,privateOFF'
for k in('next','next_action','next_available_safe_action'):x[k]=result['next']
x['owned_gpu_work_remaining']=False;x['goal_complete']=x['goal_achieved']=False
put(state,x)
print(json.dumps(dict(passed=True,actual_GPU_test=True,artifact_hashes_verified=32,parent_ms=t['native_ms_per_call'],candidate_ms=t['candidate_ms_per_call'],latency_change_percent=t['latency_delta_pct'],order_strata=strata,selected='R584')))
