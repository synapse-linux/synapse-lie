# SPDX-License-Identifier: MIT
"""Reprice the selected normal client's exact saved profiles; no GPU work."""
from collections import Counter,defaultdict
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import re

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
Q=E/'r655-ssm-grid4-normal8k';F=E/'r606-selected-sustained-profile'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(Q/'window-plan.json');root=Q/p['label'];v=read(Q/'verification.json')
strong=read(root/'strong-closure.json');saved=read(root/'independent-review.json')
assert v['passed'] and v['external_passed'] and saved['passed']
assert read(Q/'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
assert read(Q/'decision.json')['normal_selected_artifact_changed']
assert sha(root/'independent-review.json')==strong['artifact_hashes']['independent-review.json']
baseline=read(F/'window-plan.json');helper=F/'stage-helpers.py'
assert sha(helper)==baseline['staged_sha256']['stage-helpers.py']
spec=importlib.util.spec_from_file_location('qualified_stage_rules',helper)
rules=importlib.util.module_from_spec(spec);spec.loader.exec_module(rules)
hc=read(E/'r649-hc-up-panel-normal8k/window-plan.json')
ssm=read(E/'r628-ssm-lds-layout-normal8k/window-plan.json')
normalizations={hc['candidate_hc_kernels'][k]:hc['native_hc_kernels'][k] for k in hc['native_hc_kernels']}
normalizations[p['candidate_kernel']]=ssm['native_ssm_kernel']
normalizations[p['native_kernel']]=ssm['native_ssm_kernel']
def family(name):return rules.family(normalizations.get(name,name))
try:family('deliberately unknown reached kernel')
except ValueError:pass
else:raise AssertionError('Unclassified kernel accepted')
families=[];kernels=[];traces=[]
for profile in saved['profiles']:
    file=root/profile['path'];assert sha(file)==profile['sha256']==strong['artifact_hashes'][profile['path']]
    with file.open() as f:events=list(csv.DictReader(f))
    events.sort(key=lambda x:(int(x['Start_Timestamp']),int(x['End_Timestamp'])))
    phase=None;chunks=0;decodes=0;seen=set();rows=[]
    for row in events:
        key=row['Agent_Id'],row['Dispatch_Id'];assert key not in seen;seen.add(key)
        start,end=int(row['Start_Timestamp']),int(row['End_Timestamp']);assert 0<=start<end
        if '::EmbedKernel(' in row['Kernel_Name']:
            grid=int(row['Grid_Size_X']);assert grid%256==0
            n=grid//256;assert n in (2048,1)
            if n==2048:assert phase!='decode';phase='prefill';chunks+=1
            else:assert chunks==4;phase='decode';decodes+=1
        if phase=='prefill':rows.append((start,end,row))
    assert chunks==4 and decodes==1 and rows
    assert rules.totals(rows)==profile['prefill']
    times=Counter();calls=Counter();ft=Counter();fc=Counter()
    fs=defaultdict(list);ks=defaultdict(list);geometries=defaultdict(Counter)
    for start,end,row in rows:
        name=row['Kernel_Name'];duration=end-start;tag=family(name)
        times[name]+=duration;calls[name]+=1;ft[tag]+=duration;fc[tag]+=1
        fs[tag].append(duration);ks[name].append(duration)
        geometry=tuple(int(row[k]) for k in ('Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z','Grid_Size_X','Grid_Size_Y','Grid_Size_Z','VGPR_Count','SGPR_Count','LDS_Block_Size','Scratch_Size'))
        geometries[name][geometry]+=1
    assert dict(times)==profile['prefill_durations_ns'] and dict(calls)==profile['prefill_counts']
    assert sum(ft.values())==sum(times.values())==profile['prefill']['kernel_ns']
    arm='candidate' if profile['candidate'] else 'control'
    for name,value in sorted(ft.items(),key=lambda x:-x[1]):
        families.append(dict(arm=arm,family=name,ms_per_2048_chunk=value/4e6,share_percent=value/profile['prefill']['kernel_ns']*100,
            dispatches_per_chunk=fc[name]/4,mean_dispatch_us=value/fc[name]/1e3,p95_dispatch_us=sorted(fs[name])[math.ceil(.95*fc[name])-1]/1e3))
    for name,value in sorted(times.items(),key=lambda x:-x[1]):
        if name.startswith('__amd_rocclr_'):
            assert family(name)=='runtime buffer operations';short=name
        else:
            match=re.search(r'::(\w+)(?:<|\()',name);assert match,name
            short=match[1]
        kernels.append(dict(arm=arm,family=family(name),short_name=short,name=name,
            ms_per_2048_chunk=value/4e6,share_percent=value/profile['prefill']['kernel_ns']*100,calls_per_chunk=calls[name]/4,
            mean_ms=value/calls[name]/1e6,p95_ms=sorted(ks[name])[math.ceil(.95*calls[name])-1]/1e6,
            observed_resource_geometries=[dict(values=list(k),calls=count) for k,count in sorted(geometries[name].items())]))
    traces.append(dict(arm=arm,path=str(file.relative_to(R)),sha256=sha(file),prefill_chunks=4,
        reached_kernel_names=len(times),unclassified_ns=0,one_diagnostic_decode_step_excluded=True,
        phase_totals=profile['prefill'],trace_interval_covered_percent=profile['prefill']['union_ns']/profile['prefill']['span_ns']*100,
        hardware_busy_percent=None,performance_timing=False))
assert len(kernels)==2*len(saved['profiles'][0]['prefill_counts'])
assert sum(x['family']=='routed experts and preparation' for x in families)==2
for name,rows in [('families.csv',families),('kernels.csv',kernels)]:
    fields=[k for k in rows[0] if k!='observed_resource_geometries']
    with (H/name).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader()
        writer.writerows({k:row[k] for k in fields} for row in rows)
source=dict(plan_path=str((Q/'window-plan.json').relative_to(R)),plan_sha256=sha(Q/'window-plan.json'),
    selected_build='build/ssm-grid4-normal-r654',selected_binary_sha256=p['candidate_binary_sha256'],
    control_binary_sha256=p['control_binary_sha256'],normal_delivery_receipt_sha256=sha(R/'docs/development/validation/qwen-ssm-grid4-normal8k-r655-2026-10-31.json'))
out=dict(schema='lie.qwen.r656-selected-normal-kernel-costs.v1',passed=True,GPU_used=False,new_model_inference=False,
    source=source,traces=traces,families=families,kernels=kernels,
    all_prefill_rows_classified=True,unknown_family_rejected=True,
    family_rule_source=str(helper.relative_to(R)),family_rule_sha256=sha(helper),role_normalizations=normalizations,
    diagnostic_times_are_not_PP_TG=True,physical_bandwidth_measured=False,occupancy_measured=False,
    selected_target_module_runtime_captured=True,all_other_module_runtime_capture_claimed=False,
    new_kernel=False,normal_default_changed=False,MTP_paused=True,future_grant=False)
(H/'costs.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_used=False,families=[x for x in families if x['arm']=='candidate'],
    largest_kernels=[{k:x[k] for k in ('short_name','ms_per_2048_chunk','share_percent','calls_per_chunk','mean_ms')} for x in kernels if x['arm']=='candidate'][:12])))
