# SPDX-License-Identifier: MIT
"""Retain every paired HC sample and the complete numerical/retirement proof."""
import base64
import csv
import hashlib
import json
from pathlib import Path
import statistics
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_text())
body=lambda x:json.dumps(x,indent=2)+'\n'
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');root=H/p['label']
v,external,replay=(read(H/n)for n in ('verification.json','external-check.json','remote-full-array-replay.json'))
strong,release,review=(read(root/n)for n in ('strong-closure.json','release.json','independent-review.json'))
assert all(r['passed']for r in (v,external,replay,strong,release,review))
assert v['actual_launch_exit']==0 and v['artifact_hashes_verified']==31 and v['local_artifact_hashes_verified']==30
assert v['full_array_CPU_replay']and replay['identical_to_frozen_review']and replay['artifact_hashes_reverified_after_replay']
assert read(H/'remote-full-array-replay-exit.json')['actual_exit_code']==0
assert strong['commands']==[dict(case='fixture',index=0,actual_exit_code=0)]and strong['independent_review_exit_code']==0
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']==external['release_sha256']
assert len(external['scans'])==2 and all(not r['kfd']and not r['owned_pids']and not any(r['groups'].values())for r in external['scans'])
assert p['leases']==[]and p['lease_policy']=='owner-waived-five-fds'and external['ports_free']=={}
assert review['exact_parent_array_pairs']==96 and sum(r['witness_values']for r in review['fp64_witnesses'])==737856
assert review['changed_input_graph_replays']==3 and review['timed_complete_array_checks']==32
assert review['actual_loaded_images_exact']and review['shared_parent_candidate_image']
events=[json.loads(line)for line in (root/'fixture.jsonl').read_text().splitlines()]
timings=[r for r in events if 'timing_round'in r];assert len(timings)==16
pairs=[]
for i in range(8):
    a,b=timings[2*i:2*i+2]
    assert a['timing_round']==b['timing_round']==i and a['balanced_prepare']!=(b['balanced_prepare'])
    assert a['warmup']==b['warmup']==(i<2)and a['calls']==b['calls']==2
    arms={r['balanced_prepare']:r['milliseconds']/2 for r in (a,b)}
    pairs.append(dict(pair=i,warmup=i<2,first_arm='candidate'if a['balanced_prepare']else'parent',
        parent_ms_per_call=arms[False],candidate_ms_per_call=arms[True],calls_per_arm=2,
        latency_change_percent=100*(arms[True]/arms[False]-1)))
measured=pairs[2:];native=statistics.mean(r['parent_ms_per_call']for r in measured)
candidate=statistics.mean(r['candidate_ms_per_call']for r in measured)
assert native==review['means_ms']['native']and candidate==review['means_ms']['candidate']
assert [r['latency_change_percent']for r in measured]==review['paired_change_percent']
assert candidate<native and review['favorable_pairs']==6 and review['discarded_samples']==0
assert max(r['candidate_ms_per_call']for r in measured)<min(r['parent_ms_per_call']for r in measured)
strata={order:dict(parent_ms=statistics.mean(r['parent_ms_per_call']for r in measured if r['first_arm']==order),
    candidate_ms=statistics.mean(r['candidate_ms_per_call']for r in measured if r['first_arm']==order))for order in ('parent','candidate')}
for s in strata.values():s['latency_change_percent']=100*(s['candidate_ms']/s['parent_ms']-1)
observations=[]
for n in ('case-0-fixture.observations.json','independent-review.observations.json'):observations+=read(root/n)
cpu=max(r['sensors']['k10temp/temp1_input']for r in observations)/1000
gpu=max(r['sensors']['amdgpu/temp1_input']for r in observations)/1000
assert cpu<=100
base=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
table=base/'HC-MOE-BALANCED-R567-PAIRS.csv'
with table.open('w',newline='')as f:
    w=csv.DictWriter(f,fieldnames=list(pairs[0]),lineterminator='\n');w.writeheader();w.writerows(pairs)
assert b'\r'not in table.read_bytes()
logs={}
for path in H.rglob('*.log'):
    raw=path.read_bytes();logs[str(path.relative_to(H))]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
(H/'logs.raw.json').write_text(body(dict(encoding='base64-original-bytes',logs=logs)))
prep=read(R/'docs/development/validation/qwen-hc-moe-balanced-preparation-2026-10-29.json')
record=dict(passed=True,state='BALANCED_HC_GPU_EXACT_COMPONENT_POSITIVE_MODEL_DELIVERY_PENDING',
    plan_sha256=sha(H/'window-plan.json'),label=p['label'],model_inference=False,quality_assessed=False,
    normal_default_changed=False,component_numerics_qualified=True,component_performance_qualified=True,
    frozen_sources_and_objects_unchanged=True,MTP_optimization_paused=True,
    numerics=dict(exact_parent_array_pairs=96,encoded_FP64_witnesses=737856,changed_input_graph_replays=3,
        continuations=2,timed_complete_array_checks=32,guard_and_negative_bit_controls=True,
        fp64_witnesses=review['fp64_witnesses'],in_place_injection=True),
    graphs=dict(nodes=2,actual_arguments=32,actual_pointers=22,block_threads=256,complete_loaded_roles=2,
        complete_co_resident_image_exact=True),
    timing=dict(parent_ms=native,candidate_ms=candidate,latency_change_percent=review['latency_change_percent'],
        favorable_pairs=6,pairs=6,warmup_pairs=2,discarded_samples=0,order_strata=strata,all_pairs=pairs,
        candidate_range_below_parent_range=True),resources=prep['resources'],
    logical_typed_request_budget=prep['logical_typed_request_budget'],
    decision='Retain the reproducible complete-operator benefit and proceed to shared C17 model integration/PP2048-TG128 qualification;no minimum-gain veto. Normal R509/R520 unchanged until delivery gates pass.',
    hardware_cause='Unassigned. The matched value-ownership axis improves the complete operator;no per-wave occupancy,physical transaction,DRAM bandwidth or model-time prediction.',
    model_performance_measured=False,real_device_fault_injected=False,CPU_peak_c=cpu,GPU_peak_c=gpu,CPU_limit_c=100,
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],
    admission=read(root/'admission.json'),external_two_scans_pass=True,leases=[],lease_policy=p['lease_policy'],
    ports_verified=False,artifact_hashes_verified=31,independent_saved_array_CPU_replay_exact=True,
    raw_archive_remote_only=True,raw_archive_bytes=replay['raw_arrays_bytes']['arrays.bin.gz'],
    raw_archive_sha256=strong['artifact_hashes']['arrays.bin.gz'],raw_uncompressed_bytes=p['array_archive_uncompressed_bytes'],
    report=str((base/'HC-MOE-BALANCED-R567.md').relative_to(R)),CSV=str(table.relative_to(R)),
    source_sha256=p['source_sha256'],future_grant=False)
dest=R/'docs/development/validation/qwen-hc-moe-balanced-component-2026-10-29.json';dest.write_text(body(record))
report=f'''<!-- SPDX-License-Identifier: MIT -->

# Balanced HC expert-value preparation — R567

The complete operator improves{native:.9f}to{candidate:.9f}ms/call
({review['latency_change_percent']:+.6f}%),all six measured pairs favorable.
Every measured candidate sample is faster than every parent sample. Both
balanced orders improve;all warm/slow samples remain. Retain the positive
component for shared-model integration,not an automatic default or model
tok/s claim.

| Order | Parent ms/call | Candidate ms/call | Latency change |
| --- | ---: | ---: | ---: |
| Parent first | {strata['parent']['parent_ms']:.9f} | {strata['parent']['candidate_ms']:.9f} | {strata['parent']['latency_change_percent']:+.6f}% |
| Candidate first | {strata['candidate']['parent_ms']:.9f} | {strata['candidate']['candidate_ms']:.9f} | {strata['candidate']['latency_change_percent']:+.6f}% |

[All eight warm/measured pairs](HC-MOE-BALANCED-R567-PAIRS.csv). Each event covers
two complete in-place continuations after identical stream-ordered resets;
transfers,oracles,graph/HSA capture and CPUchecks are outside events. This is
the selected current issue-fence control,not the old register-even control.
Native machine body/fullmetadata matches selected R509;all12oldfunctions stay.

Only the first producer's value ownership changes:two native waves hold512
values and the other six256;the candidate holds320per wave using8main+2tail
values/thread. Original per-value ordered expert/shared FMAs and all subsequent
residual,norm,half,next-injection math and four barriers remain. Both kernels
use91VGPR,36SGPR,20992bytesLDS,no scratch/spills,112byte/16argument ABI.
Narrower tail requests cost more logical requests but identical bytes;this is
charged in the preparation record,not hidden as a memory-traffic reduction.
No physical transaction/occupancy/bandwidth ceiling or per-wave cause is proved.

All96complete F32/F16 array pairs,737856independent encoded FP64witnesses,
three changed-input graph replays and32timed full-output checks pass. Actual
two nodes/32arguments/22pointers,INJECT/NEXT alias and two complete loaded image
roles are verified. Zero/asymmetric/tail and used1/10/32cases,guards and rejecting
bit/image/argument controls remain. No original-model quality or injected real
device-fault qualification is claimed.

Fixture,maskedpreflight,frozenreview,driver,collection and independent saved-array
CPUreplay exit0;31artifact hashes verify. Raw archive{record['raw_archive_bytes']}B
stays remotely hash-bound;30original metadata/code artifacts are archived locally.
Sampled CPU/GPU peaks{cpu:.3f}/{gpu:.3f}C,CPUlimit100C. Strong
`{v['strong_sha256']}`;release`{v['release_sha256']}` at{release['released_at']}.
Two external owned PID/start/group scans and KFDempty,boot/modelstat/registry
links pass. Leases=[]under waiver;no waived-lock/port verification claim.
No own job/waiter/reservation/futuregrant remains.

Next link the qualified body through the existing shared C17 phase/shape/target
selector and numerical entry,with ordinary2048row prefill only and existing
MTP/decode/other-shape fallbacks. Bench and server must bind the same core and
numerical archive. Then measure canonical original-Q2 PP2048/chunk2048/TG128
corpuswalks with all compatible accepted features. Preserve all small benefits,
old negative experiments and normalR509/R520 until those gates pass;MTPpaused.
'''
(base/'HC-MOE-BALANCED-R567.md').write_text(report)
state=read(H.parent/'CURRENT.json')
rr=dict(label=p['label'],plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],
    release_sha256=v['release_sha256'],workload_passed=True,independent_retirement_verified=True,
    actual_launch_exit=0,external_passed=True,status=record['state'])
state['latest_release']=rr;state['latest_remote_window']=rr;state['owned_gpu_work_remaining']=False
state['latest_completed_block']='R567balanced HC completeGPU96pairs/737856FP64/graphs/wholeimage/31hashes/exactCPUreplay/external closure pass. Operator1.704276to1.675687ms(-1.677495%),6/6favorable,bothorders;positive retained,sharedmodel delivery pending.'
state['next']='P05:integrate the R567qualified balanced HC producer through shared C17 phase/shape/target selection and common bench/server numerical entry,then canonical originalmodel PP2048/TG128 delivery. No minimumgain veto;normalR509/R520 and MTPpause stay until qualified.'
state['r567']=dict(status=record['state'],record=str(dest.relative_to(R)),sha256=sha(dest),
    GPU_qualified=True,component_positive=True,normal_default_changed=False)
(H.parent/'CURRENT.json').write_text(body(state))
print(json.dumps(dict(passed=True,parent_ms=native,candidate_ms=candidate,
    latency_change_percent=review['latency_change_percent'],favorable_pairs=6,CPU_peak_c=cpu,GPU_peak_c=gpu)),flush=True)
