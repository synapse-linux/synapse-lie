# SPDX-License-Identifier: MIT
"""Publish exact-object GPU numerics and the complete-operator negative result."""
import csv,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json')
s=read(root/'strong-closure.json');release=read(root/'release.json');review=read(root/'independent-review.json')
external=read(H/'external-check.json');replay=read(H/'remote-full-array-replay.json');b=read(H/'build-result.json')
assert all(x['passed']for x in (v,s,release,review,external,replay))
assert len(s['artifact_hashes'])==v['artifact_hashes_verified']==34 and v['local_artifact_hashes_verified']==33
assert v['full_array_CPU_replay']and replay['identical_to_frozen_review']and replay['artifact_hashes_reverified_after_replay']
assert replay['artifact_hashes_verified']==s['artifact_hashes']
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']==external['release_sha256']and release['future_grant']is False
assert len(external['scans'])==2 and all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in external['scans'])
for key in ('source_sha256','analysis_source_sha256'):
 for name,want in p[key].items():assert sha(R/name)==want,name
for name,want in p['staged_sha256'].items():assert sha(R/p['local_inputs'][name])==want,name
assert sha(R/b['object']['path'])==b['object']['sha256']and not b['numerical_object_recompiled']
for x in read(R/'docs/development/validation/qwen-ssm-q8-tap-cache-preparation-2026-10-30.json')['selected_builds'].values():assert sha(R/x['path'])==x['sha256']
q=review['case_results']['numerical'];t=q['timing'];pairs=t['pairs']
assert q['full_array_pairs']==22 and q['fp64_witness_pairs']==44 and q['graph_replays']==3
assert q['timed_complete_array_comparisons']==48 and q['negative_controls']==22 and q['exact_bits']is True
assert q['changed_graph_coefficients_independently_checked']['coefficient_values']==122880
assert q['changed_graph_inputs_independently_checked']and q['original_F16_input_buffer_graph_replay_checked']
assert len(pairs)==8
samples=[];strata=[]
for x in pairs:
 a=x['native_ms']/x['calls'];c=x['candidate_ms']/x['calls']
 samples.append(dict(round=x['timing_round'],warmup=x['warmup'],first='candidate'if x['first']else'parent',calls=x['calls'],parent_ms_per_call=a,candidate_ms_per_call=c,latency_delta_percent=100*(c/a-1)))
for first in (0,1):
 rows=[x for x in pairs if not x['warmup']and x['first']==first];calls=sum(x['calls']for x in rows)
 a=sum(x['native_ms']for x in rows)/calls;c=sum(x['candidate_ms']for x in rows)/calls
 strata.append(dict(first='candidate'if first else'parent',pairs=len(rows),parent_ms_per_call=a,candidate_ms_per_call=c,latency_delta_percent=100*(c/a-1)))
assert t['latency_delta_pct']>0 and t['improving_pairs']==0 and all(x['latency_delta_percent']>0 for x in strata)
with(D/'SSM-INPUT-BUFFER-COMPONENT-R615-R2-SAMPLES.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=list(samples[0]),lineterminator='\n');w.writeheader();w.writerows(samples)
peaks={}
for f in root.glob('*.observations.json'):
 for row in read(f):
  for key,value in row.get('sensors',{}).items():
   if key.endswith('temp1_input'):peaks[key]=max(peaks.get(key,-100000),int(value))
next_step='Keep this exact input-buffer variant private OFF:all six measured complete-operator pairs and both order means regress. No unchanged model retry. Re-audit the current dominant fixed/routed families and historical prepared-operand/HC evidence before selecting the next material source axis. R584 selected,MTP paused;2300PP/37AR and broader P01/P05/E/F remain open.'
result=dict(schema='lie.qwen.ssm-input-buffer-component.v1',passed=True,actual_GPU_test=True,run=p['label'],
 plan_sha256=sha(H/'window-plan.json'),actual_fixture_exit=0,frozen_independent_review_exit=0,actual_driver_exit=0,
 immutable_numerical_object=b['object'],numerical_object_recompiled=False,binary=b['binary'],loaded_complete_module=b['image'],
 complete_output_pairs=22,FP64_witness_pairs=44,full_output_exact_bits=True,compared_bytes=q['compared_bytes'],
 changed_input_graph_replays=3,changed_coefficient_proof=q['changed_graph_coefficients_independently_checked'],
 actual_input_buffer_graph_coherence_passed=True,timed_complete_output_pairs=48,negative_array_controls=22,
 graph_contract=t['captured_graph'],timing=t,order_strata=strata,
 decision='Numerical gate passes;complete-operator latency+1.249947%,all six measured pairs and both order strata regress. This concrete candidate stays private OFF;no unchanged model retry.',
 model_caller_integrated=False,normal_default_changed=False,selected='R584',MTP_paused=True,
 model_inference=False,model_throughput_assessed=False,task_quality_assessed=False,new_precision_narrowing=False,
 CPU_CTests=11,ASan_UBSan_LSan=True,method_negative_controls=60,fresh_state_negative_controls=20,
 prior_attempt=read(H/'retry-history.json'),artifact_hashes_verified=34,local_artifact_hashes_verified=33,
 exact_saved_CPU_replay_remote=True,raw_full_arrays_retained_remote=True,raw_full_arrays_collected_locally=False,
 external_two_scans_passed=True,external_scans_precede_CPU_replay=True,extra_post_replay_scan_claimed=False,
 strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],
 CPU_peak_C=peaks['k10temp/temp1_input']/1000,GPU_peak_C=peaks['amdgpu/temp1_input']/1000,CPU_limit_C=100,
 leases=[],lease_policy='owner-waived-five-fds',ports=[],waived_checks_claimed=False,owned_GPU_work_remaining=False,
 future_grant=False,goal_complete=False,next=next_step)
put(H/'result.json',result);receipt=R/'docs/development/validation/qwen-ssm-input-buffer-component-2026-10-30.json';put(receipt,result)
rows='\n'.join(f"| {x['round']} | {'warmup'if x['warmup']else'measured'} | {x['first']} | {x['parent_ms_per_call']:.6f} | {x['candidate_ms_per_call']:.6f} | {x['latency_delta_percent']:+.4f}% |"for x in samples)
text=f'''<!-- SPDX-License-Identifier: MIT -->
# SSM original-F16 input addressing: actual GPU test R615-r2

R614 now has actual GPU numerical and complete-operator evidence. The specific
typed-buffer input variant is slower and stays private OFF. R584 remains
selected;MTP stays paused. These milliseconds are not model PP/TG.

| Complete projection plus convolution boundary,2048 rows | Native | Input buffer |
|---|---:|---:|
| Mean ms/call | {t['native_ms_per_call']:.9f} | {t['candidate_ms_per_call']:.9f} |
| Latency change | reference | {t['latency_delta_pct']:+.6f}% |

All six measured pairs regress. Both order means regress:parent first
{strata[0]['latency_delta_percent']:+.6f}%,candidate first
{strata[1]['latency_delta_percent']:+.6f}%. All8 alternating rounds,including
two declared warmups,remain below and in the CSV. No slow sample is dropped.
Three distinct weight banks and24 equal complete conditioning calls precede
each arm. Copies,graph creation,oracles and archival writes remain outside
GPU events. Timing includes the unchanged convolution boundary.

| Round | Status | First | Native ms/call | Candidate ms/call | Change |
|---:|---|---|---:|---:|---:|
{rows}

[Every sample](SSM-INPUT-BUFFER-COMPONENT-R615-R2-SAMPLES.csv).

The immutable R614 object is reused without numerical recompilation. Actual
loaded26-function module/native160byte ABI/block256/grid16x64 are verified.
Twenty-two complete array pairs compare bit for bit,44 FP64 witnesses and
history/tail/guard/store checks pass. Three graph replays change activations
and all40960 original F32 coefficients;all122880 coefficient values are
independently checked. The input-buffer path observes each refresh. All22
corrupted arrays are rejected;48 timed full-output comparisons also pass.
Original full-array/FP64/timing/conditioning oracles remain unchanged.

Only address delivery of existing F16 activations changes. Original Q8 bytes,
scales,F16 reconstruction,ordered WMMA/F32 arithmetic,convolution/history/tails,
tilings,prefetch and48KiB LDS remain. No precision conversion,repacking or
additional global memory is introduced. Static VGPR used211to210 but descriptor
reservation248 is unchanged. No physical-bandwidth,occupancy or causal-stall
claim follows from ISA counts or the timing negative.

The first frozen R615 attempt exited255 on TCP connect timeout before remote
execution. Read-only recovery proves its remote directory/admission absent,
unchanged R612 release/boot and empty KFD. This separately frozen r2 retains
the same binary/object/input/limits;the original failure remains preserved.
No GPU command from the failed attempt is claimed. The successful r2 fixture,
frozen review,driver and exact saved remote CPU replay all exit0.

All34 hashes verify;33 small artifacts are collected locally. Full arrays stay
remote under SHA and are replayed there on CPU,without claiming local full-array
collection. Both external scans precede replay:owned PID/start/groups absent,
KFD empty,boot/model-stat/registry links exact. CPU/GPU peaks
{result['CPU_peak_C']:.3f}/{result['GPU_peak_C']:.3f}C,CPU limit100C. Leases/ports
are owner-waived and empty;no waived check is claimed. No model inference,
remote build,install,tuning,conversion,foreign cleanup or future grant occurs.

Next: {next_step}

Strong SHA256 `{v['strong_sha256']}`.
Release SHA256 `{v['release_sha256']}`.
[Result receipt](../../../../../development/validation/qwen-ssm-input-buffer-component-2026-10-30.json).
'''
(D/'SSM-INPUT-BUFFER-COMPONENT-R615-R2.md').write_text(text)
state=H.parent/'CURRENT.json';c=read(state);c['r615_first_attempt']=c['r615']
c['r615']=dict(receipt=str(receipt.relative_to(R)),actual_GPU_test=True,passed=True,numerical_gate=True,
 concrete_candidate_OFF=True,latency_change_percent=t['latency_delta_pct'],improving_pairs=0,
 model_caller_integrated=False,normal_default_changed=False)
c['r614']['actual_GPU_qualification_result']=str(receipt.relative_to(R))
last=dict(label=p['label'],plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],passed=True,external_passed=True,exact_CPU_replay=True,artifact_hashes_verified=34,future_grant=False)
for key in ('latest_release','latest_actual_release','latest_remote_window','latest_window'):c[key]=last
c['active_gpu_window']=c['active_runtime']=None;c['owned_gpu_work_remaining']=False
c['goal_complete']=c['goal_achieved']=False;c['latest_completed_block']='R615-r2 actual original-input buffer qualification;numerics pass,latency+1.249947%,private OFF,34hash/exact CPU replay/two external scans'
for key in ('next','next_action','next_available_safe_action','current_work'):c[key]=next_step
put(state,c)
prov=R/'third_party/gufo/qwen-ssm-input-buffer-qualification.json';z=read(prov)
z.update(actual_GPU_launch_verified=True,numerical_GPU_qualified=True,performance_assessed=True,
 GPU_qualification_scope='Complete synthetic operator only;timing regresses+1.249947%,private OFF,no model/default',
 actual_GPU_result=str(receipt.relative_to(R)),normal_default_changed=False)
put(prov,z)
print(json.dumps(dict(passed=True,actual_GPU_test=True,native_ms=t['native_ms_per_call'],candidate_ms=t['candidate_ms_per_call'],latency_change_percent=t['latency_delta_pct'],order_strata=strata,selected='R584',model_retry=False)))
