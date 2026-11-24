# SPDX-License-Identifier: MIT
"""Publish the measured complete operator, keeping the model gate visibly open."""
import csv
import hashlib
import json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,data):Path(p).write_text(json.dumps(data,indent=2)+'\n')
p=read(H/'window-plan.json');v=read(H/'verification.json');root=H/p['label']
s=read(root/'strong-closure.json');release=read(root/'release.json')
review=read(root/'independent-review.json');ext=read(H/'external-check.json')
replay=read(H/'remote-full-array-replay.json');b=read(H/'build-result.json')
assert v['passed']and s['passed']and review['passed']and ext['passed']and replay['passed']
assert len(s['artifact_hashes'])==v['artifact_hashes_verified']==33
assert v['local_artifact_hashes_verified']==32 and v['full_array_CPU_replay']
assert replay['artifact_hashes_verified']==s['artifact_hashes']and replay['artifact_hashes_reverified_after_replay']
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']and release['future_grant']is False
assert len(ext['scans'])==2 and all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in ext['scans'])
for name,want in p['analysis_source_sha256'].items():assert sha(R/name)==want,name
for name,want in p['source_sha256'].items():assert sha(R/name)==want,name
for name,want in p['staged_sha256'].items():assert sha(R/p['local_inputs'][name])==want,name
assert sha(R/b['object']['path'])==b['object']['sha256']
for x in read(R/'docs/development/validation/qwen-ssm-q8-tap-cache-preparation-2026-10-30.json')['selected_builds'].values():assert sha(R/x['path'])==x['sha256']
q=review['case_results']['numerical'];t=q['timing'];pairs=t['pairs']
assert q['full_array_pairs']==22 and q['fp64_witness_pairs']==44 and q['graph_replays']==3
assert q['timed_complete_array_comparisons']==48 and len(pairs)==8
assert q['changed_graph_coefficients_independently_checked']['coefficient_values']==122880
samples=[];strata=[]
for row in pairs:
    a=row['native_ms']/row['calls'];c=row['candidate_ms']/row['calls']
    samples.append(dict(round=row['timing_round'],warmup=row['warmup'],first='candidate'if row['first']else'parent',calls=row['calls'],parent_ms_per_call=a,candidate_ms_per_call=c,latency_delta_percent=(c/a-1)*100))
for first in(0,1):
    rows=[x for x in pairs if not x['warmup']and x['first']==first]
    calls=sum(x['calls']for x in rows);a=sum(x['native_ms']for x in rows)/calls;c=sum(x['candidate_ms']for x in rows)/calls
    strata.append(dict(first='candidate'if first else'parent',pairs=len(rows),parent_ms_per_call=a,candidate_ms_per_call=c,latency_delta_percent=(c/a-1)*100))
assert t['latency_delta_pct']<0 and t['improving_pairs']==5 and all(x['latency_delta_percent']<0 for x in strata)
with(D/'SSM-Q8-TAP-CACHE-COMPONENT-R610-SAMPLES.csv').open('w',newline='')as f:
    w=csv.DictWriter(f,fieldnames=list(samples[0]),lineterminator='\n');w.writeheader();w.writerows(samples)
peaks={}
for path in root.glob('*.observations.json'):
    for row in read(path):
        for key,value in row.get('sensors',{}).items():
            if key.endswith('temp1_input'):peaks[key]=max(peaks.get(key,-100000),int(value))
next_step='Retain the small positive operator candidate. Wire a private OFF/ON caller into the shared selected R584 core, prove the actual source/module/caller selection, then qualify matched original-model C1 AR corpus-walk PP2048/chunk2048/TG128, cache/reset policy unchanged. Report PP and AR separately; no model speed/default claim from R610. MTP remains paused; P01/P05 and 2300PP/37AR remain open.'
result=dict(schema='lie.qwen.ssm-q8-tap-cache-component.v1',passed=True,actual_GPU_test=True,
    run=p['label'],plan_sha256=sha(H/'window-plan.json'),actual_fixture_exit=0,frozen_independent_review_exit=0,actual_driver_exit=0,
    immutable_numerical_object=b['object'],numerical_object_recompiled=False,binary=b['binary'],loaded_complete_module=b['image'],
    complete_output_pairs=22,FP64_witness_pairs=44,changed_input_graph_replays=3,
    changed_coefficient_proof=q['changed_graph_coefficients_independently_checked'],timed_complete_output_pairs=48,
    negative_array_controls=q['negative_controls'],graph_contract=t['captured_graph'],timing=t,order_strata=strata,
    decision='Numerical gate passed; complete-operator latency -0.537135%,5/6 pairs and both order means improve. Retain candidate for original-model qualification; no arbitrary gain threshold. R584 remains selected.',
    model_caller_integrated=False,normal_default_changed=False,selected='R584',MTP_paused=True,
    model_inference=False,model_throughput_assessed=False,task_quality_assessed=False,new_precision_narrowing=False,
    CPU_CTests=10,ASan_UBSan_LSan=True,method_negative_controls=len(read(H/'method-checks.json')['negative_controls']),
    fresh_state_negative_controls=len(read(H/'freeze-checks.json')['invalid_fresh_states_rejected']),
    initial_local_method_exit=1,corrected_local_method_exit=0,initial_local_method_failure='Coefficient replay budget/contract added to draft after initial expected-scope assembly; validation correctly refused before SSH. Exact expected contract refreshed and CPU tests passed before freeze. Both exits retained.',
    artifact_hashes_verified=33,local_artifact_hashes_verified=32,exact_saved_CPU_replay_remote=True,
    raw_full_arrays_retained_remote=True,raw_full_arrays_collected_locally=False,external_two_scans_passed=True,
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],
    CPU_peak_C=peaks['k10temp/temp1_input']/1000,GPU_peak_C=peaks['amdgpu/temp1_input']/1000,CPU_limit_C=100,
    leases=[],lease_policy='owner-waived-five-fds',ports=[],waived_checks_claimed=False,
    owned_GPU_work_remaining=False,future_grant=False,goal_complete=False,next=next_step)
put(H/'result.json',result)
receipt=R/'docs/development/validation/qwen-ssm-q8-tap-cache-component-2026-10-30.json';put(receipt,result)
rows='\n'.join(f"| {x['round']} | {'warmup'if x['warmup']else'measured'} | {x['first']} | {x['parent_ms_per_call']:.6f} | {x['candidate_ms_per_call']:.6f} | {x['latency_delta_percent']:+.4f}% |"for x in samples)
text=f'''<!-- SPDX-License-Identifier: MIT -->
# SSM coefficient reuse: actual complete-operator GPU test R610

R609 now has an actual GPU numerical and timing result. Complete-operator
latency improves by {-t['latency_delta_pct']:.6f}%. Retain this small positive
candidate for the original-model comparison. R584 remains selected; MTP is
paused. These milliseconds are **not model PP/TG throughput**.

| Projection plus convolution boundary, 2048 rows | Parent | Coefficient reuse |
|---|---:|---:|
| Mean milliseconds per complete call | {t['native_ms_per_call']:.9f} | {t['candidate_ms_per_call']:.9f} |
| Latency change | reference | {t['latency_delta_pct']:+.6f}% |

Five of six measured pairs improve. Mean latency improves in both ordering
strata: parent first {strata[0]['latency_delta_percent']:+.6f}%, candidate first
{strata[1]['latency_delta_percent']:+.6f}%. One measured pair regresses and remains
in the result. No minimum-gain threshold or slow-sample exclusion is applied.
Eight alternating rounds include two declared warmups and six measured pairs.
Each arm executes three complete calls on distinct weight banks, after equal
24-call conditioning. Copies, graph construction, oracles and archival writes
remain outside the GPU event interval.

| Round | Status | First arm | Parent ms/call | Candidate ms/call | Change |
|---:|---|---|---:|---:|---:|
{rows}

[All samples as CSV](SSM-Q8-TAP-CACHE-COMPONENT-R610-SAMPLES.csv).

The immutable R609 numerical object is linked without recompilation. The
actual loaded complete 26-function module matches the frozen image. Parent
and candidate use native 16x64 projection grids, block256 and the full160-byte
ABI. Three actual graphs bind16 nodes,13 edges and152 argument values.

Eleven eager/tail/replay cases pass22 complete output-array comparisons and
44 FP64 witnesses. Three graph replays change both activations and every
original F32 convolution coefficient. All122880 coefficient values are retained
and independently checked bit for bit against the specified replay pattern.
Truncated, swapped, stale and one-bit-corrupted coefficient payloads are rejected
by CPU controls. All22 deliberately corrupted output arrays are rejected. Timing
rounds additionally verify48 complete output pairs against retained references.
The original numerical and graph oracles remain unchanged.

Ten CPU CTest groups, including ASan/UBSan/LSan graph checks, pass. There are
{result['method_negative_controls']} method and20 fresh-state negative controls.
An initial local method check correctly rejects a mismatch between the declared
coefficient archive contract and its expected scope. It is corrected before
freeze or SSH; both actual exits are preserved. This is separate from the
successful actual GPU fixture and frozen review, which both exit0.

Original Q8_0 codes/scales, existing F16 reconstruction, ordered K16 WMMA/F32
accumulation, original F32 convolution and history/tails remain unchanged.
The only kernel axis is coefficient delivery into4KiB of existing48KiB LDS.
Register reservation, LDS allocation and CTA-barrier count stay unchanged.
No physical-DRAM, occupancy or model speed attribution follows from static
instruction counts or this complete-operator timing alone.

All33 artifact hashes verify. A separate exact saved CPU replay succeeds on
.157 after two external retirement scans;32 small artifacts, including the
coefficient sidecar, are collected locally. Full output arrays remain remotely
under their SHA, without a claim of local full-array collection. Owned
PID/start/groups are absent, KFD is empty, and boot/model metadata/registry
receipt links match. Scans precede CPU replay; no later scan is claimed.
CPU/GPU peaks are{result['CPU_peak_C']:.3f}/{result['GPU_peak_C']:.3f} C with CPU limit100 C.

The owner waived locks and ports; none are claimed checked. No model inference,
remote build, install, tuning, payload hash, conversion, foreign cleanup or
future grant occurs. Selected bench/server hashes remain unchanged.

Next: {next_step}

Strong SHA256 `{v['strong_sha256']}`.
Release SHA256 `{v['release_sha256']}`.
[Machine-readable result](../../../../../development/validation/qwen-ssm-q8-tap-cache-component-2026-10-30.json).
'''
(D/'SSM-Q8-TAP-CACHE-COMPONENT-R610.md').write_text(text)
state=H.parent/'CURRENT.json';x=read(state)
x['r610']=dict(receipt=str(receipt.relative_to(R)),actual_GPU_test=True,passed=True,numerical_gate=True,
    latency_change_percent=t['latency_delta_pct'],improving_pairs=5,decision='Retain positive candidate for model qualification',model_caller_integrated=False,normal_default_changed=False)
x['r609']['actual_GPU_qualification_result']=str(receipt.relative_to(R))
for k in('active_gpu_window','active_runtime'):x[k]=None
last=dict(label=p['label'],plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],passed=True,external_passed=True,exact_CPU_replay=True,artifact_hashes_verified=33,future_grant=False)
for k in('latest_release','latest_actual_release','latest_remote_window','latest_window'):x[k]=last
for k in('last_completed_block','latest_completed_block'):x[k]='R610 actual R609 coefficient-reuse GPU qualification; numerical pass,operator latency -0.537135%,model gate open'
for k in('next','next_action','next_available_safe_action'):x[k]=next_step
x['owned_gpu_work_remaining']=False;x['goal_complete']=x['goal_achieved']=False
x['current_goal_turn_classification']='progress:actual R610 GPU arrays/coefficient lifetime/complete operator timing,33hash exact CPU replay,owned closure/release/two external scans'
put(state,x)
provenance=R/'third_party/gufo/qwen-ssm-q8-tap-cache-qualification.json';x=read(provenance)
x.update(GPU_qualified=True,GPU_qualification_scope='Complete synthetic operator; original-model caller/PP/TG qualification still pending',GPU_result=str(receipt.relative_to(R)))
put(provenance,x)
print(json.dumps(dict(passed=True,actual_GPU_test=True,parent_ms=t['native_ms_per_call'],candidate_ms=t['candidate_ms_per_call'],latency_change_percent=t['latency_delta_pct'],order_strata=strata,selected='R584',model_gate_pending=True)))
