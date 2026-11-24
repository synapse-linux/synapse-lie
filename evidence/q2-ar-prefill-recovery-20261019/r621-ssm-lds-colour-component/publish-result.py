# SPDX-License-Identifier: MIT
"""Publish the actual GPU result, preserving the failed frozen review separately."""
import csv,hashlib,json,statistics
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
root=H/'lie-ssm-lds-colour-20261030-r621'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plan=read(root/'plan.json');s=read(root/'strong-closure.json');release=read(root/'release.json')
v=read(H/'verification.json');recovery=read(H/'cpu-review-recovery/CPU-recovery-result.json')
assert v['passed']is False and v['actual_launch_exit']==1 and s['independent_review_exit_code']==1
assert s['commands']==[dict(actual_exit_code=0,case='numerical',index=0)]
assert v['external_passed']and recovery['passed']and recovery['frozen_artifacts_unchanged']
assert recovery['numerical_oracles_unchanged']and recovery['GPU_used']is False
q=recovery['full_array_cpu_replay']['case_results']['numerical'];timing=q['timing']
pairs=timing['pairs'];measured=[p for p in pairs if not p['warmup']]
orders=[]
for first in (0,1):
 rows=[p for p in measured if p['first']==first]
 a=sum(p['native_ms']for p in rows)/sum(p['calls']for p in rows)
 b=sum(p['candidate_ms']for p in rows)/sum(p['calls']for p in rows)
 orders.append(dict(first=first,native_ms=a,candidate_ms=b,latency_delta_pct=(b/a-1)*100,pairs=len(rows)))
assert timing['improving_pairs']==6 and all(x['latency_delta_pct']<0 for x in orders)
rows=[]
for p in pairs:
 rows.append(dict(round=p['timing_round'],warmup=p['warmup'],first='native'if p['first']==0 else'candidate',calls=p['calls'],native_graph_ms=p['native_ms'],candidate_graph_ms=p['candidate_ms'],native_ms_per_call=p['native_ms']/p['calls'],candidate_ms_per_call=p['candidate_ms']/p['calls'],latency_delta_pct=(p['candidate_ms']/p['native_ms']-1)*100))
csvpath=D/'SSM-LDS-COLOUR-COMPONENT-R621-SAMPLES.csv'
with csvpath.open('w',newline='')as stream:
 writer=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(rows)
build=read(H/'build-result.json');external=read(H/'external-check.json')
receipt=dict(schema='synapse-lie.ssm-lds-colour-component-result.v1',run_id=plan['label'],plan_sha256=sha(root/'plan.json'),
 source_commit=plan['source_commit'],source_sha256=build['source_sha256'],passed=False,
 frozen_window_passed=False,actual_GPU_test=True,actual_fixture_exit_code=0,frozen_independent_review_exit_code=1,
 actual_driver_exit_code=1,actual_collection_exit_code=1,frozen_failure_preserved=True,
 failure='New LDS-colour schema missing from the full-array reader allowlist and planned-operator schema class; assertion before array/log review.',
 CPU_schema_recovery_passed=True,CPU_recovery_exit_code=read(H/'cpu-review-recovery/CPU-recovery-exit.json')['actual_exit_code'],
 CPU_recovery_GPU_used=False,CPU_recovery_source_sha256=recovery['source_sha256'],
 original_frozen_failure_reproduced=recovery['frozen_failure_reproduced'],
 original_artifacts_unchanged=True,numerical_oracles_unchanged=True,
 actual_GPU_numerical_qualified=True,CPU_CTests=11,CPU_method_negatives=60,CPU_fresh_state_negatives=20,
 numerical_object_recompiled=False,numerical_object=build['object'],loaded_image=build['image'],binary=build['binary'],
 full_array_pairs=q['full_array_pairs'],FP64_witness_pairs=q['fp64_witness_pairs'],changed_graph_replays=q['graph_replays'],
 timed_full_array_pairs=q['timed_complete_array_comparisons'],one_bit_negative_controls=q['negative_controls'],
 changed_coefficient_values=q['changed_graph_coefficients_independently_checked']['coefficient_values'],
 exact_bits=q['exact_bits'],guards=q['guards'],complete_operator_timing=timing,order_strata=orders,
 model_inference=False,model_performance_assessed=False,performance_assessed=False,operator_performance_assessed=True,
 quality_assessed=False,hardware_bank_conflicts_assessed=False,physical_DRAM_bandwidth_assessed=False,
 full_array_CPU_replay=True,artifact_hashes_verified=len(recovery['artifact_hashes_verified']),local_artifact_hashes_verified=v['local_artifact_hashes_verified'],
 raw_arrays_collected_locally=False,raw_arrays_retained_remote=True,
 strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],
 external_passed=external['passed'],external_scans=external['scans'],
 CPU_limit_C=100,CPU_recovery_peak_C=max(recovery['peak_cpu_mc'].values())/1000,
 lease_policy='owner-waived-five-fds',leases=[],ports=[],normal_default_changed=False,selected_build='R584',
 MTP_optimization_paused=True,owned_GPU_work_remaining=False,future_grant=False,evidence_root=str(H.relative_to(R)),
 CPU_recovery_result=str((H/'cpu-review-recovery/CPU-recovery-result.json').relative_to(R)),
 next='Retain the small positive and wire this exact private operator through the shared C17 model/core caller; qualify fixed PP2048/chunk2048/TG128 C1 AR corpus-walk and separate attribution against selected R584 before any default change.')
receiptpath=R/'docs/development/validation/qwen-ssm-lds-colour-component-r621-2026-10-30.json'
receiptpath.write_text(json.dumps(receipt,indent=2)+'\n')
report='''<!-- SPDX-License-Identifier: MIT -->
# R621: actual K32-coloured LDS GPU comparison

R621 executes R620's private SSM address permutation on `.157`/gfx1151.
The actual GPU fixture exits0. The frozen reviewer, driver and collector exit1:
the array reader omitted the new schema from its allowlist and planned-operator
class, before reading logs/arrays. These original failures remain preserved.
A corrected GPU-masked CPU replay of the same hash-verified raw output passes;
it also reproduces the original assertion. No numerical oracle, GPU binary,
original saved file, sample or performance bound was changed. There was one
GPU command, with no unchanged GPU retry.

The recovered complete operator mean is **4.823040 to4.743649ms**, a
**1.646083% latency reduction**, with all6 measured pairs improving. The
candidate remains private for a shared-core original-model comparison; no PP/TG
or task-quality improvement is established and R584 stays selected,MTPpaused.

## What was actually tested

The exact R620 immutable26-function object is linked without recompilation.
Its25 native bodies/metadata remain exact. Parent/candidate are selected-buffer2
SSM Q8/F16 projection plus F32 convolution and boundary/history handling, at
M16384/K2560,2048tokens. BM256/BN128/BK2/WM8/WN1,256threads,wave32,12arguments/
160bytes,49152LDS bytes,211used/248reserved VGPR,zero scratch and ordered math
are unchanged. Only the A/B LDS slot permutation differs. No model access,
weight conversion, tuning or remote compilation occurs.

- Five R620 source CPU/sanitizer tests precede this scope. R621's11 focused
  reviewer/C17 graph/ASan+UBSan tests pass, together with60 method refusals and
  20 fresh-state controls. The corrected11-test run also passes. A new real-
  reader parser regression rejects invalid plans and reaches the log read for
  the valid new schema; absent arrays never count as numerical qualification.
- The actual fixture emits77 records:11cases/22 complete output pairs,44 FP64
  witnesses, tails/history/guards,3 replays with changed inputs and coefficients,
  122880 independently checked coefficient values, full loaded-image identity
  and complete graph arguments.48 timed output comparisons pass.22 deliberate
  one-bit array corruptions are rejected by the unchanged numeric oracle.
- Every one of34 inventory hashes is verified before and after the complete
  CPU replay.33 non-array artifacts are collected locally. The original raw
  archive remains remotely retained; no multi-GB duplicate was required.
- Two external scans verify retired owned PID/start/groups and empty KFD;
  release/strong/registry/boot/model-stat links pass. FiveFD/port checks are
  owner-waived (`leases=[]`, `ports=[]`), not claimed as performed. No own GPU
  work remains. CPU recovery peaks at76C under the100C limit.

## Every timing sample

HIP events time three complete operators over three distinct weight banks per
arm. Eight conditioning graph replays/24calls per arm occur outside each event.
The two declared warmups are retained and excluded from the following means;
no measured sample is dropped. The table divides each event by three calls.

| Round | Warmup | First | Native ms/operator | Candidate ms/operator | Latency delta |
|---|---|---|---:|---:|---:|
'''
for p in rows:report+=f"| {p['round']} | {'yes'if p['warmup']else'no'} | {p['first']} | {p['native_ms_per_call']:.6f} | {p['candidate_ms_per_call']:.6f} | {p['latency_delta_pct']:+.6f}% |\n"
report+='''
[All raw event and normalized samples](SSM-LDS-COLOUR-COMPONENT-R621-SAMPLES.csv)
include the declared warmups. Native-first and candidate-first strata both
improve:4.833382to4.732425ms(-2.088750%) and4.812698to4.754873ms(-1.201513%).
Six-pair individual improvements range from0.558656% to2.780487%. This is a
matched component observation, not proof of whole-model throughput or reduced
physical bank conflicts. The R620 source-derived service model remains a
hypothesis about mechanism; no hardware LDS counter claim follows.

## Failure, recovery and retained evidence

The frozen full-array reader fails at`review-ssm-wave16.py:271`. Only its new
schema acceptance and planned-operator classification are corrected; the CPU
recovery window reader points at that isolated corrected copy. Array bitwise,
FP64, required-store, guard, coefficient, module and graph checks are identical.
The previous mocked wrapper regression did not exercise this inner schema gate;
the additional real-reader test does. No original file or exit code is rewritten.

'''
rel='../../../../../../'+str(H.relative_to(R))
report+=f'''- [Frozen fixture/reviewer and collected metadata]({rel}/lie-ssm-lds-colour-20261030-r621/independent-review.json).
- [Frozen failure/closure verification]({rel}/verification.json).
- [Corrected complete saved-array CPU replay]({rel}/cpu-review-recovery/CPU-recovery-result.json).
- [CPU recovery source manifest]({rel}/cpu-review-recovery/manifest.json).
- [Focused11-test log]({rel}/reviewer-correction-ctest/command.log).
- [Machine-readable qualification receipt](../../../../../development/validation/{receiptpath.name}).

Frozen plan SHA256:`{receipt['plan_sha256']}`.
Strong closure:`{receipt['strong_sha256']}`.
Release:`{receipt['release_sha256']}` at`{receipt['released_at']}`.

The original frozen window remains failed; numeric/timing qualification above
comes from the separately recorded corrected CPU recovery of its completed GPU
outputs. R620 is the preparation record and R621 is its actual GPU follow-up.
Next is the same private variant through the shared C17 caller and canonical
model corpus-walk/attribution; no default promotion before that comparison.
'''
(D/'SSM-LDS-COLOUR-COMPONENT-R621.md').write_text(report)
# Keep all current aliases on the actual latest release, not an old plan.
cpath=R/'evidence/q2-ar-prefill-recovery-20261019/CURRENT.json';current=read(cpath)
latest=dict(label=plan['label'],plan_sha256=receipt['plan_sha256'],strong_sha256=receipt['strong_sha256'],
 release_sha256=receipt['release_sha256'],released_at=release['released_at'],passed=False,actual_exit_code=1,
 fixture_exit_code=0,external_passed=True,exact_CPU_replay=True,corrected_CPU_recovery_passed=True,
 artifact_hashes_verified=34,frozen_review_exit_code=1,future_grant=False,receipt=str(receiptpath.relative_to(R)))
for k in ('latest_release','latest_remote_window','latest_window','latest_actual_release'):current[k]=dict(latest)
current['latest_completed_block']=current['last_completed_block']='R621 actual GPU LDS-colour fixture0/frozen reviewer1 preserved; corrected exact CPU replay qualifies22arraypairs/44FP64/3graphs/34hashes; complete operator latency-1.646083%,6of6pairs; private for model comparison'
for k in ('next','next_action','current_work'):current[k]=receipt['next']
current['active_gpu_window']=current['active_runtime']=None
current['r621']=dict(receipt=str(receiptpath.relative_to(R)),plan_sha256=receipt['plan_sha256'],
 driver_exec_session=46346,CPU_CTests=11,actual_GPU_test=True,GPU_result_available=True,fixture_exit_code=0,
 frozen_review_exit_code=1,driver_exit_code=1,CPU_recovery_passed=True,actual_GPU_numerical_qualified=True,
 operator_performance_assessed=True,model_performance_assessed=False,
 native_complete_operator_ms=timing['native_ms_per_call'],candidate_complete_operator_ms=timing['candidate_ms_per_call'],
 latency_delta_pct=timing['latency_delta_pct'],improving_pairs=6,artifact_hashes_verified=34,
 external_passed=True,normal_default_changed=False)
current['r620']['actual_GPU_followup']='R621; see r621 and receipt. Preparation-only flags below describe R620 itself.'
cpath.write_text(json.dumps(current,indent=2)+'\n')
provpath=R/'third_party/gufo/qwen-ssm-lds-colour-qualification.json';prov=read(provpath)
prov['actual_GPU_followup']=str(receiptpath.relative_to(R));prov['GPU_followup_frozen_failure_preserved']=True
prov['GPU_followup_corrected_CPU_replay_passed']=True;prov['normal_default_changed']=False
provpath.write_text(json.dumps(prov,indent=2)+'\n')
print(json.dumps(dict(passed=True,model_inference=False,native_ms=timing['native_ms_per_call'],candidate_ms=timing['candidate_ms_per_call'],latency_delta_pct=timing['latency_delta_pct'],improving_pairs=6,report=str((D/'SSM-LDS-COLOUR-COMPONENT-R621.md').relative_to(R)))))
