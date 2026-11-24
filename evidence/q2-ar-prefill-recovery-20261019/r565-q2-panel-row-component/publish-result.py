# SPDX-License-Identifier: MIT
"""Retain the complete row-coordinate component result and signed timings."""
import base64
import csv
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_text())
body=lambda x:json.dumps(x,indent=2)+'\n'
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');root=H/p['label']
v,external,replay=(read(H/n)for n in ('verification.json','external-check.json','remote-full-array-replay.json'))
strong,release,review=(read(root/n)for n in ('strong-closure.json','release.json','independent-review.json'))
assert all(x['passed']for x in (v,external,replay,strong,release,review))
assert v['actual_launch_exit']==0 and v['artifact_hashes_verified']==30 and v['full_array_CPU_replay']
assert replay['identical_to_frozen_review'] and replay['artifact_hashes_reverified_after_replay']
assert read(H/'remote-full-array-replay-exit.json')['actual_exit_code']==0
assert strong['commands']==[dict(case='fixture',index=0,actual_exit_code=0)] and strong['independent_review_exit_code']==0
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']==external['release_sha256']
assert len(external['scans'])==2 and all(not r['kfd'] and not r['owned_pids'] and not any(r['groups'].values())for r in external['scans'])
assert p['leases']==[] and p['lease_policy']=='owner-waived-five-fds' and external['ports_free']=={}
assert review['full_array_pairs']==729 and review['FP64_witnesses']==4560 and review['timed_full_array_pairs']==672
assert review['nodes']==99 and review['edges']==96 and review['actual_arguments']==1374
assert review['complete_loaded_images']==3 and review['full_loaded_storage_exact']
samples=review['timing']['samples'];assert len(samples)==14
native=sum(r['native_ms']for r in samples[2:])/(12*192)
candidate=sum(r['panel_ms']for r in samples[2:])/(12*192)
assert native==review['timing']['native_ms_per_call'] and candidate==review['timing']['panel_ms_per_call']
assert all(r['panel_ms']>r['native_ms']for r in samples[2:])
observations=[]
for n in ('case-0-fixture.observations.json','independent-review.observations.json'):observations+=read(root/n)
cpu=max(r['sensors']['k10temp/temp1_input']for r in observations)/1000
gpu=max(r['sensors']['amdgpu/temp1_input']for r in observations)/1000
assert cpu<=100
isa=read(H.parent/'r564-q2-panel-row-coordinates/ISA-proof.json')
base=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
table=base/'Q2-PANEL-ROW-COMPONENT-R565.csv'
with table.open('w',newline='')as f:
    writer=csv.DictWriter(f,fieldnames=['pair','warmup','first_arm','calls','conditioning_graphs','native_ms','panel_ms','native_us_per_call','panel_us_per_call','latency_delta_percent'],lineterminator='\n')
    writer.writeheader()
    for r in samples:writer.writerow(dict(pair=r['timing_round'],warmup=r['warmup'],first_arm=r['first'],calls=r['calls'],
        conditioning_graphs=r['conditioning_graphs'],native_ms=r['native_ms'],panel_ms=r['panel_ms'],
        native_us_per_call=r['native_ms']*1000/192,panel_us_per_call=r['panel_ms']*1000/192,
        latency_delta_percent=100*(r['panel_ms']/r['native_ms']-1)))
assert b'\r' not in table.read_bytes()
logs={}
for f in H.rglob('*.log'):
    raw=f.read_bytes();logs[str(f.relative_to(H))]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
(H/'logs.raw.json').write_text(body(dict(encoding='base64-original-bytes',logs=logs)))
record=dict(passed=True,state='ROW_COORDINATE_GPU_EXACT_BUT_SLOWER_NO_NORMAL_ADMISSION',
    plan_sha256=sha(H/'window-plan.json'),label=p['label'],original_weight_model_inference=False,
    quality_assessed=False,normal_default_changed=False,MTP_optimization_paused=True,
    frozen_sources_and_numerical_objects_unchanged_during_window=True,
    numerics=dict(full_array_pairs=729,timed_full_array_pairs=672,encoded_FP64_witnesses=4560,full_pack_pairs=1,
        physical_k=768,logical_k=640,active_slots=10,exact_bits=True,maximum_FP64_absolute_error=review['FP64_maximum_absolute_error']),
    graphs=dict(graphs=3,nodes=99,edges=96,arguments=1374,refreshes=3,source_patches=3,
        changed_activation_and_routes_and_weight_words=True,complete_loaded_images=3,full_images_exact=True),
    timing=review['timing'],static_resources=isa['resources'],
    decision='Retain the exact row-coordinate adapter privately. It still loses all12 matched pairs to native;do not promote decode/uploader or rerun the unchanged model. Preserve R559 short-prefill positive.',
    target_family_role='P03 single-layout compatibility;not a claim of dominant AR cost',
    cause='Unassigned. Address arithmetic and memory delivery remain hypotheses;no physical transaction,bandwidth or occupancy causal verdict.',
    copied_weight_bytes_removed=0,current_model_duplicate_bytes=15854469120,
    model_performance_measured=False,bandwidth_measured=False,real_device_fault_injected=False,
    CPU_peak_c=cpu,GPU_peak_c=gpu,CPU_limit_c=100,strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
    released_at=release['released_at'],admission=read(root/'admission.json'),external_two_scans_pass=True,
    leases=[],lease_policy=p['lease_policy'],ports_verified=False,artifact_hashes_verified=30,
    independent_saved_array_CPU_replay_exact=True,raw_archive_remote_only=True,
    raw_archive_bytes=replay['raw_arrays_bytes']['arrays.bin.gz'],raw_archive_sha256=strong['artifact_hashes']['arrays.bin.gz'],
    raw_uncompressed_bytes=review['raw_array_uncompressed_bytes'],independent_raw_EOF_verified=True,
    report=str((base/'Q2-PANEL-ROW-COMPONENT-R565.md').relative_to(R)),CSV=str(table.relative_to(R)),
    source_sha256=p['source_sha256'],future_grant=False)
dest=R/'docs/development/validation/qwen-q2-panel-row-component-2026-10-29.json'
dest.write_text(body(record))
report=f'''<!-- SPDX-License-Identifier: MIT -->

# Scalar Q2 panel row-coordinate result — R565

Complete GPU parity passes. The row-coordinate panel consumer still loses to
the matched original row-major control in all12 measured pairs,both orders.
The normal native decoder/uploader remains selected.

| Matched resident synthetic consumer | Mean microseconds per call |
| --- | ---: |
| Original row-major | {native*1000:.6f} |
| Row-coordinate lossless panel | {candidate*1000:.6f} |
| Candidate latency change | {100*(candidate/native-1):+.6f}% |

[All14 pairs](Q2-PANEL-ROW-COMPONENT-R565.csv),including two declared warmups,
are retained. Every arm executes4replays of a complete48bank graph after two
conditioning graphs. Banks cover480distinct expert IDs in a512expert tensor;
ten slots,M2560,physicalK768/logicalK640,inputQ8stride32. Allocation,upload,
packing and CPU checks are outside resident-consumer timing. This is not a
model PP/TG measurement or a startup-amortization result.

Only weight address preparation changes:encode the original row/expert before
the unchanged Kloop. Original code/scale/half2 addresses,Q2/Q8 dot arithmetic,
reduction order,tails and inactive stores remain. Static native/prior-panel/
row-coordinate packets473/527/515,VGPR78/79/83;all LDS/scratch/spills/barriers0.
Allthree complete loaded images match the frozen fixture,including unchanged
integer pack. The old panel's R563 timing is historical,not a third matched arm;
do not infer its causal speed difference from these separate windows.

All729complete F32 pairs,including672timed pairs,match bit-for-bit. Independent
encoded FP64 replay covers4560witnesses and physical padding,asymmetric headers,
zero/extreme/sparse inputs,empty/mixed slots and expert/panel boundaries. Full
guards pass;four refused enqueues preserve output. Three captured refreshes
change activations,route order and original code words;99nodes/96edges/1374raw
arguments are verified. Complete source/panel bytes and retained output EOF are
checked by the frozen reader and an identical independent CPU replay. Actual
device faults and original-model quality were not assessed.

R559's reproducible short-prefill positive remains retained. P03single-layout
admission still needs a consumer without this measured penalty,other reached
Q2consumers and shared source/graph/plan ownership. Model duplicated bytes
removed=0;the experimental mirror remains15,854,469,120bytes. The address-axis
instance is resolved;an unchanged model retry is not justified. R509/R520 and
MTPpause remain. Physical bandwidth and the remaining penalty's cause are
unmeasured;static instruction reduction alone does not admit a variant.

Fixture,preflight,frozen review,driver,collection and exact CPU replay exit0;
30artifact hashes verify. Sampled CPU/GPU peaks{cpu:.3f}/{gpu:.3f}C,CPUlimit100C.
Strong `{v['strong_sha256']}`,release `{v['release_sha256']}` at
{release['released_at']}. Two external owned PID/start/group scans and KFD are
empty;boot/modelstat/registry links match. Leases=[]under ownerwaiver;no lock
or port verification claim. No own job/waiter/reservation/futuregrant remains.
Raw arrays remain hash-bound remotely;all29nonraw artifacts are archived locally.
'''
(base/'Q2-PANEL-ROW-COMPONENT-R565.md').write_text(report)
state=read(H.parent/'CURRENT.json')
rr=dict(label=p['label'],plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],
    release_sha256=v['release_sha256'],workload_passed=True,independent_retirement_verified=True,
    actual_launch_exit=0,external_passed=True,status=record['state'])
state['latest_release']=rr;state['latest_remote_window']=rr;state['owned_gpu_work_remaining']=False
state['latest_completed_block']='R565 row-coordinate Q2panel full GPU gate:729exactpairs/4560FP64/3changedgraphs/3images/30hashes/exact CPUreplay/external closure pass. Native44.225359 versus panel45.766708us,+3.485216%,0/12favorable;private only,R509/R520/MTPpause preserved.'
state['next']='P03single-layout compatibility remains open after exact but slower row-coordinate instance. No unchanged model retry. Revisit current dominant P01/P02/P05/P07 priced stages and new memory-delivery hypotheses before another private variant;retain R559shortprefill positive and normalR509/R520.'
state['r565']=dict(status=record['state'],record=str(dest.relative_to(R)),sha256=sha(dest),GPU_qualified=True,
    normal_default_changed=False,copied_weight_bytes_removed=0)
(H.parent/'CURRENT.json').write_text(body(state))
print(json.dumps(dict(passed=True,record=str(dest.relative_to(R)),native_us=native*1000,panel_us=candidate*1000,
    latency_delta_percent=100*(candidate/native-1),CPU_peak_c=cpu,GPU_peak_c=gpu)),flush=True)
