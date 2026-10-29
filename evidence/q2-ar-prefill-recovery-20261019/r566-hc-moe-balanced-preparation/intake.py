# SPDX-License-Identifier: MIT
"""Bind current complete-phase costs and price one HC ownership hypothesis."""
import csv
import hashlib
import json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
P=H.parent/'r559-q2-panel-short-model256k'
read=lambda p:json.loads(p.read_text())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(P/'window-plan.json');root=P/p['label']
v=read(P/'verification.json');replay=read(P/'independent-exact-CPU-replay.json')
assert v['passed'] and replay['saved_review_exactly_reproduced']
strong=read(root/'strong-closure.json')
assert sha(root/'strong-closure.json')==v['strong_sha256']
assert sha(root/'independent-review.json')==strong['artifact_hashes']['independent-review.json']
review=read(root/'independent-review.json');profile=review['profiles'][0]
assert not profile['candidate'] and profile['depth']==262144
trace=root/profile['path'];assert sha(trace)==profile['sha256']==strong['artifact_hashes'][profile['path']]
attribution=R/'docs/development/validation/qwen-q2-panel-short-profile-attribution-2026-10-29.json'
a=read(attribution);assert a['passed'] and a['unclassified_kernel_ns']==a['unclassified_dispatches']==0
assert a['plan_sha256']==sha(P/'window-plan.json')
for name,digest in a['outputs'].items():assert sha(P/name)==digest,name
rows=list(csv.DictReader((P/'PROFILE-STAGES.csv').open()))
families=sorted((r for r in rows if r['case']==profile['case']and r['phase']=='prefill_full'),key=lambda r:-int(r['kernel_ns']))
total=sum(int(r['kernel_ns'])for r in families)
assert total==sum(profile['prefill_durations_ns'].values())
assert abs(sum(float(r['share_percent'])for r in families)-100)<1e-9
names=[n for n in profile['prefill_durations_ns']if 'HcMoeHalfIssueFenceKernel('in n]
assert len(names)==1;symbol=names[0]
assert profile['prefill_counts'][symbol]==46*128
target_ns=profile['prefill_durations_ns'][symbol]
chunks=[]
for frontier in (2048,8192,131072,262144):
    chunk=sorted((r for r in rows if r['case']==profile['case']and r['phase']=='prefill_chunk'and int(r['frontier'])==frontier),key=lambda r:-int(r['kernel_ns']))
    chunks.append(dict(frontier=frontier,families=[dict(family=r['family'],ms=int(r['kernel_ns'])/1e6,share_percent=float(r['share_percent']))for r in chunk]))
addresses=[]
for thread in range(256):
    addresses += [(thread,c,thread*8+c)for c in range(8)]
    addresses += [(thread,c+8,2048+thread*2+c)for c in range(2)]
assert sorted(i for _,_,i in addresses)==list(range(2560))
record=dict(passed=True,GPU_used=False,new_model_run=False,
    selected_profile=dict(path=str(trace.relative_to(R)),sha256=profile['sha256'],case=profile['case'],
        depth=262144,chunk=2048,contexts=128,diagnostic_TG=1,model_performance_claim=False),
    complete_prefill_kernel_ms=total/1e6,unclassified_dispatches=0,unclassified_kernel_ms=0,
    ranked_families=[dict(family=r['family'],ms=int(r['kernel_ns'])/1e6,share_percent=float(r['share_percent']),calls=int(r['calls']))for r in families],
    representative_chunks=chunks,target=dict(symbol=symbol,calls=profile['prefill_counts'][symbol],ms=target_ns/1e6,
        complete_prefill_share_percent=100*target_ns/total,mean_us=target_ns/profile['prefill_counts'][symbol]/1000,
        selected_normal='R509',family='P05 HC projection and mixing',
        input_storage='existing F16 routed expert activations;F32 weights/shared/residual',
        new_weight_requantization=False,new_precision_narrowing=False),
    axis='Within-CTA producer value ownership only;one ordered expert FMA chain per output.',
    native_wave_values=[512,512,256,256,256,256,256,256],candidate_wave_values=[320]*8,
    native_longest_wave_values=512,candidate_longest_wave_values=320,per_row_values=2560,
    expert_rows=10,expert_F16_input_bytes_per_2048row_call=2048*10*2560*2,
    residual_F32_input_and_output_bytes_each=2048*4*2560*4,
    shared_F32_input_bytes=2048*2560*4,normalized_half_output_bytes=2048*4*2560*2,
    logical_tensor_read_write_footprints_unchanged=True,physical_transactions_measured=False,
    per_value_expert_shared_order_unchanged=True,later_normalization_injection_body_unchanged=True,
    data_owner_checks=len(addresses),all_required_values_exactly_one_owner=True,
    expected_speedup=None,achieved_bandwidth=None,measured_bandwidth_ceiling=None,
    complete_GPU_arrays_graphs_images_and_balanced_timing_required=True,
    source_records={str(path.relative_to(R)):sha(path)for path in [
        P/'verification.json',P/'independent-exact-CPU-replay.json',root/'independent-review.json',attribution,
        R/'kernels/hip/qwen_flash/hc_moe_half_body.inc',R/'kernels/hip/qwen_flash/hc_moe_issue_fence.hpp',
        R/'tools/qualification/hc-moe-balanced-map.h',R/'tools/qualification/hc-moe-balanced-prepare.inc']},
    normal_default_changed=False,future_grant=False)
(H/'intake.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,target_ms=target_ns/1e6,
    target_share_percent=100*target_ns/total,HC_share_percent=next(float(r['share_percent'])for r in families if r['family']=='HC projection and mixing'))),flush=True)
