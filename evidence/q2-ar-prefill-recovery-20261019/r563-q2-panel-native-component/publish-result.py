# SPDX-License-Identifier: MIT
"""Publish the closed scalar-panel result without promoting a slower route."""
import base64
import csv
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent
R=H.parents[2]
read=lambda p:json.loads(p.read_text())
body=lambda x:json.dumps(x,indent=2)+'\n'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


p=read(H/'window-plan.json');root=H/p['label']
v=read(H/'verification.json');external=read(H/'external-check.json')
replay=read(H/'remote-full-array-replay.json');strong=read(root/'strong-closure.json')
release=read(root/'release.json');review=read(root/'independent-review.json')
assert all(x['passed'] for x in [v,external,replay,strong,release,review])
assert v['actual_launch_exit']==0 and v['artifact_hashes_verified']==30
assert v['full_array_CPU_replay'] and replay['identical_to_frozen_review']
assert read(H/'remote-full-array-replay-exit.json')['actual_exit_code']==0
assert strong['commands']==[dict(case='fixture',index=0,actual_exit_code=0)]
assert strong['independent_review_exit_code']==0
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']==external['release_sha256']
assert len(external['scans'])==2 and all(not r['kfd'] and not r['owned_pids'] and not any(r['groups'].values()) for r in external['scans'])
assert p['leases']==[] and p['lease_policy']=='owner-waived-five-fds' and external['ports_free']=={}
footer=read(H/'raw-size-footer-check.json')
assert footer['passed'] and footer['bytes_read']==10 and footer['uncompressed_mod32']==p['array_archive_uncompressed_bytes']
assert review['full_array_pairs']==729 and review['FP64_witnesses']==4560
assert review['nodes']==99 and review['edges']==96 and review['actual_arguments']==1374
assert review['complete_loaded_images']==3 and review['full_loaded_storage_exact']
samples=review['timing']['samples'];assert len(samples)==14
native=sum(r['native_ms'] for r in samples[2:])/(12*192)
candidate=sum(r['panel_ms'] for r in samples[2:])/(12*192)
assert native==review['timing']['native_ms_per_call'] and candidate==review['timing']['panel_ms_per_call']
assert all(r['panel_ms']>r['native_ms'] for r in samples[2:])
observations=[]
for name in ['case-0-fixture.observations.json','independent-review.observations.json']:
    observations+=read(root/name)
cpu=max(r['sensors']['k10temp/temp1_input'] for r in observations)/1000
gpu=max(r['sensors']['amdgpu/temp1_input'] for r in observations)/1000
assert cpu<=100
base=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
table=base/'Q2-PANEL-NATIVE-COMPONENT-R563.csv'
with table.open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=['pair','warmup','first_arm','calls','conditioning_graphs','native_ms','panel_ms','native_us_per_call','panel_us_per_call','latency_delta_percent'],lineterminator='\n')
    writer.writeheader()
    for r in samples:
        writer.writerow(dict(pair=r['timing_round'],warmup=r['warmup'],first_arm=r['first'],
            calls=r['calls'],conditioning_graphs=r['conditioning_graphs'],native_ms=r['native_ms'],panel_ms=r['panel_ms'],
            native_us_per_call=r['native_ms']*1000/192,panel_us_per_call=r['panel_ms']*1000/192,
            latency_delta_percent=100*(r['panel_ms']/r['native_ms']-1)))
assert b'\r' not in table.read_bytes()
logs={}
for path in H.rglob('*.log'):
    if path.is_file():
        raw=path.read_bytes();logs[str(path.relative_to(H))]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),base64=base64.b64encode(raw).decode())
(H/'logs.raw.json').write_text(body(dict(encoding='base64-original-bytes',logs=logs)))
record=dict(passed=True,state='SCALAR_PANEL_GPU_EXACT_BUT_SLOWER_NO_NORMAL_ADMISSION',
    plan_sha256=sha(H/'window-plan.json'),label=p['label'],
    original_weight_model_inference=False,quality_assessed=False,
    source_changed=False,numerical_objects_changed=False,normal_default_changed=False,
    MTP_optimization_paused=True,
    numerics=dict(full_array_pairs=729,timed_full_array_pairs=672,encoded_FP64_witnesses=4560,
        full_pack_pairs=1,physical_k=768,logical_k=640,active_slots=10,exact_bits=True,
        maximum_FP64_absolute_error=review['FP64_maximum_absolute_error']),
    graphs=dict(graphs=3,nodes=99,edges=96,arguments=1374,refreshes=3,source_patches=3,
        changed_activation_and_routes_and_weight_words=True,complete_loaded_images=3,full_images_exact=True),
    timing=review['timing'],decision='Retain the correct compatibility adapter privately; do not replace ordinary native decode or the normal uploader. Resolve its measured transport penalty before a single-layout model admission.',
    target_family_role='P03 single-layout compatibility; not a new claim that this stage dominates ordinary AR',
    body_resources=dict(native_packets=473,panel_packets=527,native_VGPR=78,panel_VGPR=79,LDS=0,scratch=0),
    cause='Unassigned. Extra address instructions and different memory delivery are hypotheses; no per-arm hardware-counter/DRAM-bandwidth causal claim.',
    copied_weight_bytes_removed=0,current_model_duplicate_bytes=15854469120,
    model_performance_measured=False,bandwidth_measured=False,real_device_fault_injected=False,
    CPU_peak_c=cpu,GPU_peak_c=gpu,CPU_limit_c=100,
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],
    admission=read(root/'admission.json'),external_two_scans_pass=True,
    leases=[],lease_policy=p['lease_policy'],ports_verified=False,
    artifact_hashes_verified=30,independent_saved_array_CPU_replay_exact=True,
    raw_archive_remote_only=True,raw_archive_bytes=replay['raw_arrays_bytes']['arrays.bin.gz'],
    raw_archive_sha256=strong['artifact_hashes']['arrays.bin.gz'],
    raw_uncompressed_bytes=review['raw_array_uncompressed_bytes'],
    independent_raw_footer_length_verified=True,post_release_footer_read_bytes=10,
    report=str((base/'Q2-PANEL-NATIVE-COMPONENT-R563.md').relative_to(R)),CSV=str(table.relative_to(R)),
    source_sha256=p['source_sha256'],future_grant=False)
dest=R/'docs/development/validation/qwen-q2-panel-native-component-2026-10-29.json'
dest.write_text(body(record))
report=f'''<!-- SPDX-License-Identifier: MIT -->

# Scalar Q2 native access to lossless panels — R563

Complete GPU parity passes. Resident scalar consumption is slower, so the
private adapter is not admitted as the normal decode route. The original Q2
arithmetic, native product selection and original model file remain unchanged.

| Matched synthetic scalar consumer | Mean microseconds per call |
| --- | ---: |
| Native row-major control | {native*1000:.6f} |
| Lossless panel field loader | {candidate*1000:.6f} |
| Candidate latency change | {100*(candidate/native-1):+.6f}% |

All12 measured pairs favor native, in both balanced orders. Two declared warmup
pairs are retained separately in the [complete CSV](Q2-PANEL-NATIVE-COMPONENT-R563.csv).
Each arm executes4 replays of the exact captured48-bank chain, after2 conditioning
graphs. The banks cover480 distinct expert IDs in one complete512-expert tensor.
Both arms use the original ten-slot C1 shape,storedK768/logicalK640,M2560,
Q8 activation stride32. Pack/upload/allocation and host checking are outside
resident-consumer timing; this is not a cold-path or whole-model tok/s result.

The same exact R561 scalar control/panel objects and qualified R549 integer pack
are linked into fixture SHA256 `{p['staged_sha256']['fixture']}`. Native machine
body/metadata matches the retained selected parent. Allthree complete runtime
images match the frozen images, including the third pack role named `carry`
by the existing capture protocol; there is no third timing arm.

All729 complete F32 output pairs match bit-for-bit, including672 timed pairs.
The independently replayed encoded FP64 oracle checks4560 witnesses; physical
padding,asymmetric headers,allinactive and mixed slots,zero/extreme/sparse inputs,
expert/panel boundaries and full output guards pass. Three captured refreshes
change activations,route order and source code words. Actual99nodes/96edges/
1374arguments are checked. One complete512-expert source/panel byte pair is
retained and independently verified. Four rejected entry calls leave outputs
unchanged. No injected real-device failure or original-model quality gate is
claimed.

Static native/panel packets473/527 and VGPR78/79,zero LDS/scratch/spills,are
retained as context. The measured loss is not attributed to address arithmetic,
physical DRAM transactions or occupancy without a discriminating measurement.
No bandwidth ceiling or new storage precision is asserted.

The short-prefill panel gain fromR559 remains retained. This negative scalar
transport result does not erase it or close broaderP03. Before single-copy
model upload,resolve the native-consumer penalty and cover other reached Q2
consumers,source/graph lifetime and the shared plan. Actual duplicated bytes
removed=0;the existing mirrored model cost remains15,854,469,120bytes. Normal
R509/R520 and the MTPpause remain unchanged. No unchanged full-model retry is
justified by this result.

Fixture/frozen review/driver/collection/exact saved-array CPU replay all exit0;
30artifact hashes verify. CPU/GPU sampled peaks{cpu:.3f}/{gpu:.3f}C,CPUlimit100C.
Strong `{v['strong_sha256']}`;release `{v['release_sha256']}` at
{release['released_at']}. Two external owned PID/start/group and KFD scans are
clear;boot/modelstat/registry linkage passes. Leases=[]under owner waiver;
no waived lock or port check is claimed. No owned job/waiter/futuregrant.
Raw arrays remain remotely at the qualified run path,hash-bound and fully
CPU-replayed;local metadata and the exact fixture archive are retained.
'''
(base/'Q2-PANEL-NATIVE-COMPONENT-R563.md').write_text(report)
state=read(H.parent/'CURRENT.json')
release_record=dict(label=p['label'],plan_sha256=sha(H/'window-plan.json'),
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],workload_passed=True,
    independent_retirement_verified=True,actual_launch_exit=0,external_passed=True,status=record['state'])
state['latest_release']=release_record
state['latest_remote_window']=release_record
state['latest_completed_block']='R563 full native-panel scalar GPU gate:729exact fullpairs/4560FP64/3changed graphs/3images/30hashes/exact CPUreplay/external closure pass. Consumer44.245852to47.004061us(+6.233826%,0/12faster);private only,no normal uploader/default change.'
state['owned_gpu_work_remaining']=False
state['next']='Existing P03:resolve the measured scalar panel delivery/address penalty before single-layout model admission;cover other reached Q2consumers/source+graph lifetime/common plan. Retain short-prefill benefit,R509/R520normal,MTPpause. No unchanged model rerun/new GPUadmission.'
state['r563']=dict(status=record['state'],record=str(dest.relative_to(R)),sha256=sha(dest),
    GPU_qualified=True,normal_default_changed=False,copied_weight_bytes_removed=0)
(H.parent/'CURRENT.json').write_text(body(state))
print(json.dumps(dict(passed=True,record=str(dest.relative_to(R)),latency_delta_percent=100*(candidate/native-1),
    native_us=native*1000,panel_us=candidate*1000,CPU_peak_c=cpu,GPU_peak_c=gpu)),flush=True)
