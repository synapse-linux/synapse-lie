# SPDX-License-Identifier: MIT
"""Retain every complete-operator sample and the positive buffer-only boundary."""
import base64,csv,hashlib,json,statistics
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json')
s=read(root/'strong-closure.json');release=read(root/'release.json');review=read(root/'independent-review.json')
external=read(H/'external-check.json');replay=read(H/'remote-full-array-replay.json');driver=read(H/'actual-window-driver-result.json')
assert v['passed'] and review['passed'] and replay['passed'] and replay['identical_to_frozen_review']
assert driver['actual_child_exit_code']==0 and not driver['timeout'] and driver['error'] is None
assert external['passed'] and len(external['scans'])==2
assert all(not a['kfd'] and not a['owned_pids'] and not any(a['groups'].values()) for a in external['scans'])
assert sha(root/'strong-closure.json')==release['strong_closure_sha256']==v['strong_sha256']
assert sha(root/'release.json')==v['release_sha256']==external['release_sha256']
assert s['plan_sha256']==release['plan_sha256']==sha(H/'window-plan.json')
assert len(s['artifact_hashes'])==v['artifact_hashes_verified']==71
assert s['artifact_hashes']==replay['artifact_hashes_verified']
assert all(review.get(k)==val for k,val in replay['full_array_cpu_replay'].items())
for name,want in p['source_sha256'].items():assert sha(R/name)==want,name
for name,file in p['local_inputs'].items():assert sha(R/file)==p['staged_sha256'][name],name
summaries={};samples=[]
for role in ('global32','buffer32'):
    timing=review['case_results'][role]['timing'];rows=timing['pairs'];assert len(rows)==8
    measured=[r for r in rows if not r['warmup']];assert len(measured)==6
    native=statistics.mean(r['native_ms']/r['calls'] for r in measured)
    candidate=statistics.mean(r['candidate_ms']/r['calls'] for r in measured)
    delta=(candidate/native-1)*100
    assert abs(delta-timing['latency_delta_pct'])<1e-10
    orders={}
    for order in (0,1):
        pair=[r for r in measured if r['first']==order]
        orders['AB' if order==0 else 'BA']=(statistics.mean(r['candidate_ms'] for r in pair)/statistics.mean(r['native_ms'] for r in pair)-1)*100
    summaries[role]=dict(native_ms=native,candidate_ms=candidate,latency_delta_pct=delta,
        improving_pairs=sum(r['candidate_ms']<r['native_ms'] for r in measured),measured_pairs=6,order_latency_delta_pct=orders,
        all_samples_retained=True,selected_for_model_followup=role=='buffer32')
    for r in rows:samples.append(dict(variant=role,round=r['timing_round'],warmup=r['warmup'],first='AB' if r['first']==0 else 'BA',
        calls=r['calls'],native_total_ms=r['native_ms'],candidate_total_ms=r['candidate_ms'],
        native_per_call_ms=r['native_ms']/r['calls'],candidate_per_call_ms=r['candidate_ms']/r['calls']))
assert summaries['global32']['latency_delta_pct']>0
assert summaries['buffer32']['latency_delta_pct']<0 and all(x<0 for x in summaries['buffer32']['order_latency_delta_pct'].values())
csvfile=D/'SSM-Q8-ADDRESS-R578-SAMPLES.csv'
with csvfile.open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=list(samples[0]),lineterminator='\n');writer.writeheader();writer.writerows(samples)
uncompressed=16*(32+44564480+128)
for role in ('global32','buffer32'):uncompressed+=2*review['case_results'][role]['compared_bytes']+22*32
assert uncompressed==p['array_archive_uncompressed_bytes']==10314300288
timing_scope='Complete SSM Q8 projection plus four-tap convolution boundary in captured GPU events; typed buffer descriptor setup included; equal per-arm conditioning; CPU copy/oracle excluded'
result=dict(schema='synapse-lie.ssm-q8-address-component.v1',passed=True,GPU_used=True,
    label=p['label'],plan_sha256=sha(H/'window-plan.json'),admission=read(root/'admission.json'),
    decision='BUFFER32_SMALL_COMPONENT_GAIN_RETAINED_GLOBAL32_REGRESSION_NOT_SELECTED_MODEL_DELIVERY_PENDING',
    numerical_qualification_passed=True,original_Q8_bytes_exact=True,all_65536_scale_bit_patterns=True,
    raw_byte_alignment_cases=16,raw_byte_alignment_phases=8,full_array_pairs=44,encoded_FP64_witnesses=88,
    changed_input_graph_replays=6,graph_nodes=32,graph_arguments=304,graph_edges=26,
    timing=summaries,timing_scope=timing_scope,minimum_gain_threshold=None,
    model_inference=False,quality_assessed=False,model_throughput_assessed=False,normal_default_changed=False,
    all_16_pair_samples=str(csvfile.relative_to(R)),all_16_pair_samples_sha256=sha(csvfile),
    artifact_hashes_verified=71,local_metadata_hashes_verified=68,exact_independent_CPU_replay=True,
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],
    external_verification_passed=True,external_owned_process_scans=2,KFD_empty_at_external_scans=True,
    model_metadata_unchanged=external['model_metadata_unchanged'],CPU_limit_C=100,
    leases=[],lease_policy='owner-waived-five-fds',ports=[],future_grant=False,
    archive_uncompressed_bytes=uncompressed,raw_archives_retained_remote=replay['raw_arrays_paths'],raw_archives_compressed_bytes=replay['raw_arrays_bytes'],
    next='Integrate only buffer32 through the shared C17/model prefill caller for the qualified native geometry, preserve original AR/fallback, then measure canonical PP2048/TG128 C1 AR through256K. Retain every small gain if whole-model/resource guards pass; no unchanged global32 retry.')
receipt=R/'docs/development/validation/qwen-ssm-q8-address-component-2026-10-29.json'
receipt.write_text(json.dumps(result,indent=2)+'\n');(H/'result.json').write_text(json.dumps(result,indent=2)+'\n')
a=summaries['global32'];b=summaries['buffer32']
text=f'''<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 SSM address comparison — R578

Actual GPU complete operators, exact R575/R576 objects, unchanged original
Q8 codes/scales, F16 operands, ordered WMMA, convolution/history and full160byte
kernel argument frames. This is a component result, not model PP/TG throughput.

| Variant | Matched native ms/call | Candidate ms/call | Latency change | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| Offset32 global | {a['native_ms']:.6f} | {a['candidate_ms']:.6f} | {a['latency_delta_pct']:+.6f}% | {a['improving_pairs']}/6 |
| Offset32 buffer | {b['native_ms']:.6f} | {b['candidate_ms']:.6f} | {b['latency_delta_pct']:+.6f}% | {b['improving_pairs']}/6 |

Each row uses its own paired native control. Do not cross-divide the controls
from the two sequential clients. Buffer AB/BA latency changes are
{b['order_latency_delta_pct']['AB']:+.6f}%/{b['order_latency_delta_pct']['BA']:+.6f}%; global
AB/BA changes are {a['order_latency_delta_pct']['AB']:+.6f}%/{a['order_latency_delta_pct']['BA']:+.6f}%.
Keep both warmups and all six measured pairs, including the unfavorable pair.
The complete captured projection+boundary cost includes buffer-resource setup;
CPU transfer, archive and oracle work are outside GPU events. Both arms receive
the same24complete conditioning calls before every event interval.

All16original integer transport cases pass at eight2byte alignment phases,
including all65536half-scale bit patterns and full code/guard bytes. Both
SSM variants pass22full paired arrays/44encoded FP64 witnesses/three changed
graph replays. Total32graph nodes/304argument values/26edges and complete
runtime-loaded images verify.71artifact hashes, exact unchanged independent
post-release CPU replay and two external owned-process/group scans pass.
KFD is empty, boot/modelstat/registry linkage verifies. All10,314,300,288raw
uncompressed bytes remain remotely in hash-verified archives.

Retain the small buffer32 benefit for shared-model prefill qualification;
do not reject it for its size. Global32 regresses and remains private OFF.
The9VGPR static reduction alone did not predict speed: both paths reduce
registers, only buffer improves the paired component mean. Neither occupancy
nor measured DRAM bandwidth/ceiling is established. NormalR509/R520 stay
unchanged until actual shared-core model/resource/AR checks pass. MTP paused.
No new precision conversion, model payload read, install/build/tuning/cleanup
or future grant. The owner waived locks; no lock/port operation is claimed.

Strong `{v['strong_sha256']}`; release `{v['release_sha256']}`.
Released `{release['released_at']}`. This records completed scans, not a new
availability or reservation claim.

[All16pair samples](SSM-Q8-ADDRESS-R578-SAMPLES.csv).
[Qualification receipt](../../../../../development/validation/qwen-ssm-q8-address-component-2026-10-29.json).
'''
(D/'SSM-Q8-ADDRESS-R578.md').write_text(text)
logs=list(H.glob('*.log'))+list(root.rglob('*.log'))
(H/'run-logs.raw.json').write_text(json.dumps({str(p.relative_to(H)):dict(sha256=sha(p),encoding='base64',data=base64.b64encode(p.read_bytes()).decode()) for p in logs},indent=2)+'\n')
current=H.parent/'CURRENT.json';state=read(current)
latest=dict(label=p['label'],plan_sha256=result['plan_sha256'],strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
    workload_passed=True,independent_retirement_verified=True,actual_launch_exit=0,external_passed=True,status=result['decision'])
state.update(latest_release=latest,latest_actual_release=latest,active_runtime=None,active_gpu_window=None,owned_gpu_work_remaining=False,
    latest_completed_block='R578actual Q8 byte/alignment/full SSM numerics and paired timing;buffer32-0.689177%retained,global32+0.501805%privateOFF',
    current_work='Deliver qualified small buffer32 SSM prefill benefit through shared C17/model caller;normal model/AR/context guards pending',
    next=result['next'],next_action=result['next'],next_available_safe_action=result['next'],
    current_goal_turn_classification='progress:R578actual GPU complete-byte/numerical/timing/replay/retirement qualified;small buffer gain retained',
    r578=dict(receipt=str(receipt.relative_to(R)),sha256=sha(receipt),GPU_used=True,passed=True,normal_default_changed=False))
current.write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(dict(passed=True,receipt_sha256=sha(receipt),timing=summaries,normal_default_changed=False)),flush=True)
