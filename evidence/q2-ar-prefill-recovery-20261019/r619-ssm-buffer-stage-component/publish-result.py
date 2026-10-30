# SPDX-License-Identifier: MIT
"""Publish local, independently verified R619 evidence without another GPU run."""
import csv,hashlib,json,re,statistics
from datetime import datetime,timezone
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def write(p,v):Path(p).write_text(json.dumps(v,indent=2)+'\n')
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json');s=read(root/'strong-closure.json');release=read(root/'release.json');ext=read(H/'external-check.json');review=read(root/'independent-review.json');q=review['case_results']['numerical'];replay=read(H/'remote-full-array-replay.json')
assert sha(H/'window-plan.json')==sha(root/'plan.json')==s['plan_sha256']==release['plan_sha256']
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']==ext['release_sha256']
assert read(H/'actual-window-driver-result.json')['actual_child_exit_code']==read(H/'collection-thermal/result.json')['exit_code']==0
assert all([v['passed'],s['passed'],release['passed'],ext['passed'],review['passed'],q['passed'],replay['passed'],replay['identical_to_frozen_review'],replay['artifact_hashes_reverified_after_replay']])
assert s['independent_review_exit_code']==read(H/'remote-full-array-replay-exit.json')['actual_exit_code']==0
assert replay['artifact_hashes_verified']==s['artifact_hashes'] and len(s['artifact_hashes'])==v['artifact_hashes_verified']==38
assert v['local_artifact_hashes_verified']==37 and v['full_array_CPU_replay'] and len(ext['scans'])==2
for scan in ext['scans']:assert not scan['kfd'] and not scan['owned_pids'] and all(not x for x in scan['groups'].values())
for name,want in s['artifact_hashes'].items():
 if Path(name).name!='arrays.bin.gz':assert sha(root/name)==want,name
for name,want in p['source_sha256'].items():assert sha(R/name)==want,name
assert q['full_array_pairs']==22 and q['fp64_witness_pairs']==44 and q['graph_replays']==3 and q['timed_complete_array_comparisons']==48
assert q['stage_intervals_qualified'] and not q['optimization_speedup_claim'] and not review['operator_performance_assessed']
assert len(re.findall(r'\d+/19 Test .*?Passed',(H/'qualifier-CTest.log').read_text()))==19
assert read(H/'legacy-harness-check.json')['passed'] and read(H/'old-owner-async-regression.json')['failure_reproduced']
# Preserve the frozen collector's legacy label and derive the actual scope from
# its frozen reviewer. It timed observation perturbation,not an optimization.
assert v['operator_performance_assessed'] is True
correction=dict(schema='synapse-lie.collection-scope-reconciliation.v1',original_verification_sha256=sha(H/'verification.json'),original_operator_performance_assessed=True,frozen_review_sha256=sha(root/'independent-review.json'),frozen_review_operator_performance_assessed=False,operator_performance_assessed=False,observation_perturbation_assessed=True,optimization_speedup_claim=False,reason='Legacy collector inferred operator-performance scope from reviewer success;the frozen reviewer explicitly distinguishes observation perturbation from optimization.',original_artifact_unchanged=True)
write(H/'collection-scope-reconciliation.json',correction)
timing=q['timing'];rows=[x for x in q['stage_records']if x['kind']==1 and x['index']>=2];assert len(rows)==6
intervals={}
for k in ['first_lookahead_issue_ms','remaining_loop_to_barrier_ms','convolution_transpose_store_issue_ms']:
 values=[x[k]['median']*1000 for x in rows]
 intervals[k]=dict(unit='microseconds',median_of_round_medians=statistics.median(values),minimum_round_median=min(values),maximum_round_median=max(values),additive_operator_latency=False)
calibration=q['timer_calibration'];cal_max=max(x['relative_error']for x in calibration['comparisons'])*100
peaks={}
for f in root.glob('*observations.json'):
 observations=read(f)
 if isinstance(observations,list):
  for row in observations:
   for key,value in row.get('sensors',{}).items():
    if key in ['k10temp/temp1_input','amdgpu/temp1_input']:peaks[key]=max(peaks.get(key,0),int(value)/1000)
with(D/'SSM-BUFFER-STAGE-R619-SAMPLES.csv').open('w',newline='')as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['round','warmup','first_arm','calls_per_arm','native_ms_per_call','instrumented_ms_per_call','latency_delta_percent'])
 for row in timing['pairs']:w.writerow([row['timing_round'],row['warmup'],row['first'],row['calls'],row['native_ms']/row['calls'],row['candidate_ms']/row['calls'],100*(row['candidate_ms']/row['native_ms']-1)])
with(D/'SSM-BUFFER-STAGE-R619-INTERVALS.csv').open('w',newline='')as f:
 w=csv.writer(f,lineterminator='\n');w.writerow(['kind','index','rows','waves','first_issue_median_us','first_issue_p95_us','remaining_loop_median_us','remaining_loop_p95_us','epilogue_issue_median_us','epilogue_issue_p95_us','all_wave_marker_span_ms'])
 for row in q['stage_records']:
  values=[]
  for k in intervals:values.extend([row[k]['median']*1000,row[k]['p95']*1000])
  w.writerow([row['kind'],row['index'],row['rows'],row['waves'],*values,row['all_wave_marker_span_ms']])
receipt=dict(schema='synapse-lie.ssm-buffer-stage-component.v1',run_id=p['label'],plan_sha256=sha(H/'window-plan.json'),source_commit=p['source_commit'],source_sha256=p['source_sha256'],passed=True,CPU_CTests=19,CPU_method_negatives=60,CPU_fresh_state_negatives=20,CPU_failed_predecessor_negatives=8,old_owner_async_failure_reproduced=True,old_owner_actual_exit_code=-6,owned_stream_completion_failure_propagated=True,actual_wrong_writes_remain_rejected=True,foreign_streams_not_retired=True,numerical_object_recompiled=False,numerical_object=read(H/'build-result.json')['object'],loaded_image=read(H/'build-result.json')['image'],actual_GPU_test=True,model_inference=False,actual_GPU_numerical_qualified=True,full_array_pairs=22,FP64_witness_pairs=44,changed_graph_replays=3,timed_full_array_pairs=48,stage_records=19,clock_calibration_cases=16,stage_intervals_qualified=True,calibration_max_relative_error_percent=cal_max,instrumentation_perturbation=q['instrumentation_perturbation'],native_complete_operator_ms=timing['native_ms_per_call'],instrumented_complete_operator_ms=timing['candidate_ms_per_call'],measured_per_wave_intervals=intervals,pure_WMMA_or_reconstruction_latency=False,resource_cause_qualified=False,physical_DRAM_bandwidth_assessed=False,performance_assessed=False,operator_performance_assessed=False,observation_perturbation_assessed=True,optimization_speedup_claim=False,quality_assessed=False,full_array_CPU_replay=True,artifact_hashes_verified=38,local_artifact_hashes_verified=37,raw_arrays_collected_locally=False,raw_arrays_retained_remote=True,strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],external_scans=ext['scans'],external_passed=True,observed_temperature_peaks_C=peaks,CPU_limit_C=100,lease_policy=p['lease_policy'],leases=p['leases'],ports=p['ports'],normal_default_changed=False,selected_build='R584',MTP_optimization_paused=True,owned_GPU_work_remaining=False,future_grant=False,evidence_root=str(H.relative_to(R)),collection_scope_reconciliation=str((H/'collection-scope-reconciliation.json').relative_to(R)),legacy_compile_audit_note='Initial copied helper targeted R618 audit paths;bytes stayed identical. Supplemental corrected helper compiles the actual R619 configuration with zero GPU work.',supplemental_legacy_audit_source_sha256=sha(H/'check-legacy-corrected.py'),next='Audit current-buffer K-loop operand delivery/reconstruction/WMMA and waits against the qualified R619 observations and retained negatives before selecting one new numerical specialization. Keep epilogue and concurrency effects separate;no pure-resource or throughput claim from wave intervals.')
path=R/'docs/development/validation/qwen-ssm-buffer-stage-component-r619-2026-10-30.json';write(path,receipt)
loop=intervals['remaining_loop_to_barrier_ms'];epi=intervals['convolution_transpose_store_issue_ms'];first=intervals['first_lookahead_issue_ms']
text=f'''<!-- SPDX-License-Identifier: MIT -->
# Selected-buffer SSM stage observation R619

The completion-order correction is qualified on GPU. R618's failure remains
preserved in commit8fa4c8cec and its original report. R619 reuses the exact R617
numerical object and27-function loaded module;none of the numerical kernels
are recompiled or changed. This qualifies a diagnostic,not a faster kernel.
R584 stays selected and MTP stays paused.

## Completion-order defect and regression

The blank-buffer check previously read through a default-stream host copy
before retiring the reset queued on its owned nonblocking stream. The CPU
fixture now defers that reset instead of completing it immediately:the old
owner aborts with the same `Rejected schedule wrote stage samples` error.
The correction waits for this stream before reading and propagates completion
failure. Tests still catch a write queued after the reset and leave a foreign
stream unretired. The guard remains in place. This fence is outside numerical
graph capture and GPU timing events. Its ordering follows [HIP stream
synchronization](https://rocm.docs.amd.com/projects/HIP/en/latest/how-to/hip_runtime_api/asynchronous.html).

19focused CTests pass,normally and with ASan/UBSan. Legacy SSM3-marker and
HC6-marker capture owners are covered alongside the new4-marker protocol.
60method,20fresh-state and8failed-predecessor controls pass. The old CPU abort
and actual failed R618 release remain failures,not rewritten as success.

## Actual GPU result

Frozen run`{p['label']}`,plan SHA256
`{receipt['plan_sha256']}`. One synthetic original-Q8/F16/F32 SSM fixture:

-22full-array pairs bit-exact,44independent FP64 witnesses and3changed
 activation/coefficient graph replays pass.
-48timed full-output comparisons,22invalid-binding refusals and full graph
 argument/edge/stamp-span and loaded-image checks pass.
-16clock calibrations and6clock argument refusals pass. The maximum measured
 long-minus-short event/clock slope error is{cal_max:.6f}% against the frozen10% bound.
-19complete timestamp records pass,including numerical tails and8timing rounds.
-Actual fixture,frozen reviewer,driver,collector and exact saved CPUreplay exit0.
 38remote inventory hashes,37local hashes and two external retirement scans pass.

## Observation perturbation,not optimization

Complete native operator:{timing['native_ms_per_call']:.9f}ms/call.
Same operator with four markers:{timing['candidate_ms_per_call']:.9f}ms/call.
Instrumentation cost:+{timing['latency_delta_pct']:.6f}%,within the predeclared
absolute mean5%/individual10% observation bounds. Neither bound was relaxed.
This is not model PP/TG or an admitted optimization gain. All8rounds,including
2declared warmups and6measured pairs,are in [the timing CSV](SSM-BUFFER-STAGE-R619-SAMPLES.csv).

| Interval per wave | Median across six round medians,us | Range of round medians,us |
|---|---:|---:|
| First lookahead issue | {first['median_of_round_medians']:.6f} | {first['minimum_round_median']:.6f}–{first['maximum_round_median']:.6f} |
| Remaining K loop through final barrier | {loop['median_of_round_medians']:.6f} | {loop['minimum_round_median']:.6f}–{loop['maximum_round_median']:.6f} |
| Convolution/transpose/store issue | {epi['median_of_round_medians']:.6f} | {epi['minimum_round_median']:.6f}–{epi['maximum_round_median']:.6f} |

[All19interval records and p95values](SSM-BUFFER-STAGE-R619-INTERVALS.csv) are
retained. Each timing record describes the final call of its three-call
graph replay; GPU events cover all three complete calls. Waves overlap:their
durations cannot be summed into whole-operator time or interpreted as additive
stage percentages. The loop interval includes
reconstruction,operand movement,WMMA and waits;it does not isolate them.
Store completion is not sampled. No occupancy,DRAM limit or resource cause is
established. The next audit targets this loop,using these observations and the
current-parent negatives rather than another unmeasured tile enlargement.

## Closure and analysis provenance

Strong SHA256`{v['strong_sha256']}`;
release SHA256`{v['release_sha256']}`,
at`{release['released_at']}`. External scans find owned PID/start/groups absent,
KFDempty,boot/model-stat unchanged and registry tail exact. Observed workload/
review CPU/GPU peaks are{peaks['k10temp/temp1_input']:.3f}/{peaks['amdgpu/temp1_input']:.3f}C against CPU100C.
Waived leases and ports are empty;no waived check is claimed. No owned GPUjob
or futuregrant remains. External scans precede the exact CPUreplay;no later
scan is claimed. No model inference,quality test or new model benchmark occurs.

The frozen collector incorrectly labels successful observation review as
`operator_performance_assessed=true`. Its original result is preserved;the
scope reconciliation uses the frozen review's explicitfalse and records
observation perturbation separately. No speed claim relies on that label.
A copied legacy compile helper initially targeted prior R618 audit paths;its
outputs stayed byte-identical. A supplemental corrected helper verifies actual
R619 compilation and retains its source/command/exit0. Neither audit issue
changes the executed GPU binary,oracles or observations.

[Delivery receipt](../../../../../development/validation/qwen-ssm-buffer-stage-component-r619-2026-10-30.json),
[actual frozen review](../../../../../../{str((root/'independent-review.json').relative_to(R))}),
[CPU test log](../../../../../../{str((H/'qualifier-CTest.log').relative_to(R))}),
and[external closure](../../../../../../{str((H/'external-check.json').relative_to(R))}) bind the complete evidence.
'''
# CommonMark list separation and readable words,without editing frozen bytes.
text=text.replace('\n-22','\n- 22').replace('\n-48','\n- 48').replace('\n-16','\n- 16').replace('\n-19','\n- 19').replace('\n-Actual','\n- Actual')
(D/'SSM-BUFFER-STAGE-COMPONENT-R619.md').write_text(text)
cp=R/'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json';state=read(cp)
state['previous_latest_release_before_R619']=state['latest_release']
last=dict(label=p['label'],plan_sha256=receipt['plan_sha256'],strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],passed=True,actual_exit_code=0,external_passed=True,exact_CPU_replay=True,artifact_hashes_verified=38,future_grant=False,receipt=str(path.relative_to(R)))
for k in ['latest_release','latest_window','latest_remote_window']:state[k]=last.copy()
for k in ['active_gpu_window','active_runtime']:state[k]=None
state['owned_gpu_work_remaining']=False
state['latest_completed_block']='R619 actual GPU SSM observation qualified after owned-stream completion fix;19CPUtests/22arraypairs/44FP64/38hashes/exactreplay/twoscans pass;no optimization gain claimed'
state['last_completed_block']=state['latest_completed_block']
for k in ['next','next_action','current_work']:state[k]=receipt['next']
state['r619']={k:receipt[k]for k in ['plan_sha256','CPU_CTests','old_owner_async_failure_reproduced','actual_GPU_test','actual_GPU_numerical_qualified','full_array_pairs','FP64_witness_pairs','stage_records','stage_intervals_qualified','native_complete_operator_ms','instrumented_complete_operator_ms','performance_assessed','optimization_speedup_claim','artifact_hashes_verified','strong_sha256','release_sha256','normal_default_changed']};state['r619']['receipt']=str(path.relative_to(R))
state['current_goal_turn_classification']='progress:completion-order defect reproduced/fixed;actual GPU full qualification and calibrated observation now pass;R618 failed proof preserved'
state['updated_at']=datetime.now(timezone.utc).isoformat();write(cp,state)
print(json.dumps(dict(passed=True,receipt=str(path.relative_to(R)),actual_GPU=True,numerical_qualified=True,observation_qualified=True,operator_optimization_claim=False,artifact_hashes_verified=38,calibration_max_error_percent=cal_max,loop_round_median_us=loop,epilogue_round_median_us=epi)))
