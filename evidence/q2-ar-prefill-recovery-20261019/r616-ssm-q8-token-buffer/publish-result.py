# SPDX-License-Identifier: MIT
"""Publish actual selected-buffer token-reuse evidence; do not infer model speed."""
import csv,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json');b=read(H/'build-result.json')
s=read(root/'strong-closure.json');release=read(root/'release.json');review=read(root/'independent-review.json')
external=read(H/'external-check.json');replay=read(H/'remote-full-array-replay.json');audit=read(H/'ISA-audit.json')
assert all(x['passed']for x in(v,s,release,review,external,replay,audit))
assert v['artifact_hashes_verified']==len(s['artifact_hashes'])==34 and v['local_artifact_hashes_verified']==33
assert replay['artifact_hashes_verified']==s['artifact_hashes'] and replay['artifact_hashes_reverified_after_replay'] and replay['identical_to_frozen_review']
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']==external['release_sha256']
assert len(external['scans'])==2 and all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in external['scans'])
for key in('source_sha256','analysis_source_sha256'):
 for name,want in p[key].items():assert sha(R/name)==want,name
for name,want in p['staged_sha256'].items():assert sha(R/p['local_inputs'][name])==want,name
assert sha(R/b['object']['path'])==b['object']['sha256'] and not b['numerical_object_recompiled']
q=review['case_results']['numerical'];t=q['timing'];pairs=t['pairs']
assert q['full_array_pairs']==22 and q['fp64_witness_pairs']==44 and q['graph_replays']==3
assert q['exact_bits'] and q['negative_controls']==22 and q['timed_complete_array_comparisons']==48
assert q['changed_graph_coefficients_independently_checked']['coefficient_values']==122880
assert q['original_values_token_buffer_graph_replay_checked']
graph=t['captured_graph'];assert graph['actual_token_grid_verified']==[16,8] and graph['actual_block_verified']==[256,512] and not graph['retained_logs_modified']
strata=[];samples=[]
for x in pairs:
 a=x['native_ms']/x['calls'];c=x['candidate_ms']/x['calls']
 samples.append(dict(round=x['timing_round'],warmup=x['warmup'],first='candidate'if x['first']else'parent',calls=x['calls'],parent_ms_per_call=a,candidate_ms_per_call=c,latency_delta_percent=100*(c/a-1)))
for first in(0,1):
 rows=[x for x in pairs if not x['warmup'] and x['first']==first];calls=sum(x['calls']for x in rows)
 a=sum(x['native_ms']for x in rows)/calls;c=sum(x['candidate_ms']for x in rows)/calls
 strata.append(dict(first='candidate'if first else'parent',pairs=len(rows),parent_ms_per_call=a,candidate_ms_per_call=c,latency_delta_percent=100*(c/a-1)))
assert t['latency_delta_pct']>0 and t['improving_pairs']==0 and all(x['latency_delta_percent']>0 for x in strata)
peaks={}
for f in root.glob('*.observations.json'):
 for row in read(f):
  for key,value in row.get('sensors',{}).items():
   if key.endswith('temp1_input'):peaks[key]=max(peaks.get(key,-100000),int(value))
next_step='Localize the selected SSM operand-preparation,WMMA and convolution/transpose costs before selecting another source axis;retain HC and routed-family attribution. Do not repeat this slower current-buffer256-token instance unchanged. R584 selected,MTP paused;2300PP/37AR and broader P01/P05/E/F remain open.'
r=dict(schema='lie.qwen.ssm-q8-token-buffer-component.v1',passed=True,actual_GPU_test=True,run=p['label'],plan_sha256=sha(H/'window-plan.json'),actual_fixture_exit=0,frozen_independent_review_exit=0,actual_driver_exit=0,immutable_numerical_object=b['object'],numerical_object_recompiled=False,binary=b['binary'],loaded_complete_module=b['image'],complete_output_pairs=22,FP64_witness_pairs=44,full_output_exact_bits=True,compared_bytes=q['compared_bytes'],changed_input_graph_replays=3,changed_coefficient_proof=q['changed_graph_coefficients_independently_checked'],timed_complete_output_pairs=48,negative_array_controls=22,graph_contract=graph,timing=t,order_strata=strata,CPU_CTests=17,ASan_UBSan_LSan=True,wrong_HIP_envelopes_rejected=7,method_negative_controls=60,fresh_state_negative_controls=20,native_functions_exact=25,original_quantized_values_preserved=True,new_precision_narrowing=False,additional_global_memory_bytes=0,physical_DRAM_traffic_measured=False,occupancy_measured=False,model_caller_integrated=False,model_throughput_assessed=False,task_quality_assessed=False,normal_default_changed=False,selected='R584',MTP_paused=True,artifact_hashes_verified=34,local_artifact_hashes_verified=33,full_arrays_retained_remote=True,full_arrays_collected_locally=False,exact_saved_CPU_replay=True,external_two_scans_passed=True,external_scans_precede_CPU_replay=True,strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],CPU_peak_C=peaks['k10temp/temp1_input']/1000,GPU_peak_C=peaks['amdgpu/temp1_input']/1000,CPU_limit_C=100,leases=[],lease_policy='owner-waived-five-fds',ports=[],waived_checks_claimed=False,owned_GPU_work_remaining=False,future_grant=False,goal_complete=False,decision='Numerical gate passes;all six measured complete-operator pairs and both order strata regress. This current-buffer256-token instance stays private OFF;no unchanged model retry.',next=next_step)
put(H/'result.json',r);receipt=R/'docs/development/validation/qwen-ssm-q8-token-buffer-component-2026-10-30.json';put(receipt,r)
with(D/'SSM-Q8-TOKEN-BUFFER-COMPONENT-R616-SAMPLES.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=list(samples[0]),lineterminator='\n');w.writeheader();w.writerows(samples)
rows='\n'.join(f"| {x['round']} | {'warmup'if x['warmup']else'measured'} | {x['first']} | {x['parent_ms_per_call']:.6f} | {x['candidate_ms_per_call']:.6f} | {x['latency_delta_percent']:+.4f}% |"for x in samples)
text=f'''<!-- SPDX-License-Identifier: MIT -->
# Selected-buffer Q8 token reuse: actual GPU comparison R616

The candidate is numerically exact but slower. It stays private OFF;R584 remains
selected and MTP remains paused. These complete-operator milliseconds are not
original-model PP/TG or Terminal Bench quality measurements.

| Projection plus convolution boundary,2048 rows | Native | Token256 |
|---|---:|---:|
| Mean ms/call | {t['native_ms_per_call']:.9f} | {t['candidate_ms_per_call']:.9f} |
| Latency change | reference | {t['latency_delta_pct']:+.6f}% |

All six measured pairs regress. Parent-first {strata[0]['latency_delta_percent']:+.6f}%
and candidate-first {strata[1]['latency_delta_percent']:+.6f}% both regress.
Eight alternating rounds include two declared warmups;no slow samples are
removed. Three distinct weight banks and24 complete conditioning calls per arm
precede each event. Complete projection and the unchanged convolution boundary
are timed;copies,graph construction,oracles and archival writes are outside.

| Round | Status | First | Native ms | Candidate ms | Change |
|---:|---|---|---:|---:|---:|
{rows}

[All samples](SSM-Q8-TOKEN-BUFFER-COMPONENT-R616-SAMPLES.csv).

## One measured hypothesis

The selected original-Q8 buffer-mode2 path now has a private BM256/BN256/BK2,
WM8/WN2 instance with512 threads,compared with BM256/BN128/BK2 WM8/WN1 and256
threads. A512-lane block owns one original Q8 block per lane;independent CPU
coordinates prove coverage of all1,310,720 Q8 blocks,the activation vectors,
masked tails and all65,536 output coordinates per tile. The original checked
256-lane helper is not broadened. Runtime guards reject unqualified envelopes.

Both arms use the single canonical numerical body and complete160byte native
ABI. Only explicit private capability checks were added;there is no second
numerical implementation. Original Q8 codes/scales,F16 reconstruction,K16 WMMA
order,F32 accumulation,four-tap convolution/history/tail and original F32
coefficients stay. No extra global allocation,repacking or precision conversion.
The original eight LDS transpose slices retire before the second wave cohort.

At2048rows,logical repeated Q8 payload falls713,031,680to356,515,840bytes,
while activation payload remains671,088,640bytes. This is25.757576%less combined
instruction payload,not measured DRAM traffic or a speed estimate. LDS rises
49,152to65,536bytes. Used VGPR211to220,reserved248to224 and static instruction
packets3868to6981 do not establish occupancy or a causal timing explanation.
All25 selected native functions and full metadata are byte-exact. The whole
26-function image is bound to actual loaded storage in the GPU qualification.

Historical R246's older global-load parent lost9.983597%;R512 fixed-N lost
4.833714% with a retained frozen-review metadata failure and separate CPU
recovery. R616 is a distinct current-buffer/full-native-ABI comparison,not a
retry of either historical instance. Its timing negative narrows this concrete
variant;it does not prove that every operand-reuse algorithm is unhelpful.

## Actual qualification and closure

Fixture,preflight,frozen independent review and driver exit0.22 full-array
pairs are bit-exact;44 FP64 witnesses,history/tails/guards/required stores and
22 corrupted-array controls pass. Three captured replays refresh activations
and122880 original F32 coefficient values independently checked.48 timed
full-output comparisons pass. Actual projection grids16x64/block256 and
8x64/block512,all full160byte arguments and graph edges verify without changing
retained logs or the original numerical/timing/conditioning oracles.

Seventeen focused CPU/sanitizer tests,seven wrong-HIP-envelope refusals,
60method and20fresh-state negatives pass. Initial local reviewer-key and
method-predecessor-name errors are retained;both were corrected before freeze,
with no remote work. No test-infrastructure or original-model behavior patch.

All34 hashes verify;33 small artifacts are local and the full arrays remain
remote under SHA. Exact saved CPU replay rechecks every artifact before/after
and reproduces the frozen review. Two external retirement scans precede replay:
owned PID/start/groups absent,KFDempty,boot/model-stat/registry receipts exact.
CPU/GPU peaks {r['CPU_peak_C']:.3f}/{r['GPU_peak_C']:.3f}C,CPUlimit100C.
Leases/ports are owner-waived and empty;no waived check is claimed. No remote
build,install,tuning,model hash,conversion,foreign cleanup or futuregrant.

Next: {next_step}

Strong SHA256 `{v['strong_sha256']}`.
Release SHA256 `{v['release_sha256']}`.
[Result receipt](../../../../../development/validation/qwen-ssm-q8-token-buffer-component-2026-10-30.json).
'''
(D/'SSM-Q8-TOKEN-BUFFER-COMPONENT-R616.md').write_text(text)
put(R/'third_party/gufo/qwen-ssm-q8-token-buffer-qualification.json',dict(schema='lie.qwen.ssm-q8-token-buffer.provenance.v1',license='MIT',upstream=dict(project='Gufo',pin='f783fedb9bea2ec7de941f6da4e02f4a4596b29e',canonical_adapted_body='kernels/hip/qwen_flash/f16_projection_body.inc'),selected_parent='R584 original-Q8 buffer-mode2 captured byR606',candidate='Private current-buffer256-token reuse over original Q8/F16/F32 values',single_canonical_numerical_body=True,new_precision_conversion=False,exact_native_GPU_functions=25,full_native_metadata_unchanged=True,numerical_object=b['object'],complete_GPU_image=b['image'],numerical_object_recompiled_for_qualifier=False,numerical_GPU_qualified=True,actual_GPU_launch_verified=True,model_caller_integrated=False,normal_default_changed=False,actual_GPU_result=str(receipt.relative_to(R)),future_grant=False))
c=read(H.parent/'CURRENT.json');c['r616']=dict(receipt=str(receipt.relative_to(R)),actual_GPU_test=True,passed=True,numerical_gate=True,concrete_candidate_OFF=True,latency_change_percent=t['latency_delta_pct'],improving_pairs=0,model_caller_integrated=False,normal_default_changed=False)
last=dict(label=p['label'],plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],passed=True,external_passed=True,exact_CPU_replay=True,artifact_hashes_verified=34,future_grant=False)
for key in('latest_release','latest_actual_release','latest_remote_window','latest_window'):c[key]=last
c['active_gpu_window']=c['active_runtime']=None;c['owned_gpu_work_remaining']=False
c['goal_complete']=c['goal_achieved']=False;c['latest_completed_block']='R616 current-buffer256token reuse:actual GPU numerical pass,latency+7.569564%,private OFF;34hash/exact CPU replay/two scans'
c['previous_goal_turn_classification']='no progress:status restatement only;revalidated source/measurements and implemented/testedR616'
c['current_goal_turn_classification']='progress:implemented and actually GPU-qualified the current-buffer token-reuse hypothesis;retained negative timing and exact numerical proof'
for key in('next','next_action','next_available_safe_action','current_work'):c[key]=next_step
put(H.parent/'CURRENT.json',c)
print(json.dumps(dict(passed=True,actual_GPU_test=True,native_ms=t['native_ms_per_call'],candidate_ms=t['candidate_ms_per_call'],latency_change_percent=t['latency_delta_pct'],order_strata=strata,selected='R584',model_retry=False)))
