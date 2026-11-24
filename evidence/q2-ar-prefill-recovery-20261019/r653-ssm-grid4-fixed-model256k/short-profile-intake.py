# SPDX-License-Identifier: MIT
"""Attribute only the already-closed R652 diagnostics while R653 runs."""
from collections import Counter
import hashlib,importlib.util,json,re
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
P=E/'r652-ssm-grid4-fixed-model8k'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(P/'window-plan.json');root=P/p['label'];strong=read(root/'strong-closure.json')
assert read(P/'verification.json')['passed'] and read(P/'publication-verification.json')['passed']
assert read(P/'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
assert sha(root/'strong-closure.json')==read(P/'verification.json')['strong_sha256']
helper=E/'r606-selected-sustained-profile/stage-helpers.py'
assert sha(helper)==read(helper.parent/'window-plan.json')['staged_sha256'][helper.name]
spec=importlib.util.spec_from_file_location('stage_rules',helper);rules=importlib.util.module_from_spec(spec);spec.loader.exec_module(rules)
hc=read(E/'r649-hc-up-panel-normal8k/window-plan.json')
ssm=read(E/'r628-ssm-lds-layout-normal8k/window-plan.json')
remap={hc['candidate_hc_kernels'][k]:hc['native_hc_kernels'][k] for k in hc['native_hc_kernels']}
remap[p['candidate_kernel']]=ssm['native_ssm_kernel'];remap[p['native_kernel']]=ssm['native_ssm_kernel']
try:rules.family('deliberately unknown current kernel')
except ValueError:pass
else:raise AssertionError('Unknown kernel was silently classified')
records=[];inputs={}
for index in [0,1]:
    name=str(index)+'-'+p['case_specs'][index]['name']+'-case-review.json'
    file=root/name;assert sha(file)==strong['artifact_hashes'][name];inputs[name]=sha(file)
    q=read(file);assert q['candidate'] is bool(index) and q['actual_prefill_chunks']==4
    assert q['target_calls']==144 and q['HC_preparation_calls']==96
    assert q['policy']['HC_preparation']['mirror_bytes']==629145600
    total=q['prefill']['kernel_ns'];families=Counter();counts=Counter();kernels=[]
    for name,ns in q['prefill_durations_ns'].items():
        family=rules.family(remap.get(name,name));n=q['prefill_counts'][name]
        assert type(ns) is int and ns>0 and type(n) is int and n>0
        families[family]+=ns;counts[family]+=n
        match=re.search(r'::(\w+)(?:<|\()',name)
        kernels.append(dict(name=match.group(1) if match else name,full_name=name,
            ms_per_chunk=ns/4e6,share_percent=100*ns/total,calls_per_chunk=n/4))
    assert sum(families.values())==total
    t=q['prefill'];assert t['kernel_ns']-t['overlap_ns']+t['gap_ns']==t['span_ns']
    records.append(dict(arm='candidate' if index else 'control',frontiers_averaged=4,
        reached_kernel_names=len(kernels),unclassified_ns=0,kernel_ms_per_chunk=total/4e6,
        signed_device_intervals=t,families=[dict(name=n,ms_per_chunk=ns/4e6,
            share_percent=ns/total*100,calls_per_chunk=counts[n]/4) for n,ns in families.most_common()],
        kernels=sorted(kernels,key=lambda x:-x['ms_per_chunk'])))
out=dict(passed=True,schema='lie.qwen.r652-completed-profile-cost-intake.v1',GPU_used=False,
    new_model_requests=0,source_run=p['label'],source_plan_sha256=sha(P/'window-plan.json'),
    closed_strong_sha256=sha(root/'strong-closure.json'),input_case_proof_sha256=inputs,
    family_reader_sha256=sha(helper),role_normalizations=remap,profiles=records,
    scope='Mean across four2Kprefill chunks in the completed8Kdiagnostics;not an isolated8Kfrontier or throughput.',
    profile_timing_is_not_throughput=True,measured_DRAM_bandwidth=False,
    achieved_occupancy_measured=False,causal_hardware_explanation_claimed=False,
    normal_default_changed=False,MTP_paused=True,future_grant=False)
(H/'short-profile-intake.json').write_text(json.dumps(out,indent=2)+'\n')
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
rows=['| Family | Control ms/chunk | Share | Fixed4 ms/chunk |','|---|---:|---:|---:|']
new={x['name']:x for x in records[1]['families']}
for x in records[0]['families']:rows.append(f"| {x['name']} | {x['ms_per_chunk']:.6f} | {x['share_percent']:.6f}% | {new[x['name']]['ms_per_chunk']:.6f} |")
tops=['| Reached kernel | Control ms/chunk | Share | Calls/chunk |','|---|---:|---:|---:|']
for x in records[0]['kernels'][:12]:tops.append(f"| {x['name']} | {x['ms_per_chunk']:.6f} | {x['share_percent']:.6f}% | {x['calls_per_chunk']:.2f} |")
text='''<!-- SPDX-License-Identifier: MIT -->
# R652 current short-profile attribution

This reads only the two completed R652original-model diagnostic profiles,
bound to their final strong artifact inventory and exact CPU replay. No new
GPU request,numerical implementation or default change. Rates of the separate
unprofiled comparison remain in the main R652report.

Means cover four2048-token chunks in the8Kdiagnostic;they are not isolated8K
frontier latency. The native and fixed4 SSM roles use the same validated
family reader. Actual selected HC names are normalized to their same operator
roles;no unclassified kernel time is dropped. All signed interval sums close.

'''+ '\n'.join(rows)+'\n\n'+ '\n'.join(tops)+'''

The fixed4 test changes only the SSM projection's traversal/compiler scheduling;
the unchanged boundary convolution is separately classified under recurrent
state. It does not optimize the entire dense/HC/attention/routed family. These
profiles cannot establish DRAM bandwidth,occupancy or a hardware cause,or
substitute for the unprofiled +0.396871%PPresult. All unrelated signed timing
differences remain in the exact saved profile ledger. The running R653full256K
comparison is a separate gate;no long-context speed is inferred here.

[Actual model result](SSM-GRID4-FIXED-MODEL8K-R652.md).
[Prior full256K family intake](HC-UP-PANEL-MODEL256K-R647-STAGES.md).
'''
(D/'SSM-GRID4-FIXED-MODEL8K-R652-STAGES.md').write_text(text)
print(json.dumps(dict(passed=True,GPU_used=False,unclassified_ns=0,top_control_families=records[0]['families'][:5],top_control_kernels=records[0]['kernels'][:3])),flush=True)
