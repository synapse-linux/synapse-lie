# SPDX-License-Identifier: MIT
"""Re-attribute every current closed R677 phase; no new GPU/model request or conversion of trace times to t/s."""
import collections,csv,hashlib,importlib.util,json,math,re
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;Q=E/'r677-iq2-header-reuse-model8k'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(Q/'window-plan.json');root=Q/p['label'];strong=read(root/'strong-closure.json')
assert read(Q/'verification.json')['passed']and read(Q/'publication-verification.json')['passed']
assert read(Q/'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
assert sha(root/'independent-review.json')==strong['artifact_hashes']['independent-review.json']
d=read(root/'independent-review.json');assert d['passed']and d['excluded_samples']==0
F=E/'r606-selected-sustained-profile';old=read(F/'window-plan.json');helper=F/'stage-helpers.py'
assert sha(helper)==old['staged_sha256']['stage-helpers.py']
spec=importlib.util.spec_from_file_location('retained_family_rules',helper);rules=importlib.util.module_from_spec(spec);spec.loader.exec_module(rules)
hc=read(E/'r649-hc-up-panel-normal8k/window-plan.json');ssm=read(E/'r628-ssm-lds-layout-normal8k/window-plan.json')
normalizations={hc['candidate_hc_kernels'][k]:hc['native_hc_kernels'][k]for k in hc['native_hc_kernels']}
normalizations[p['candidate_iq2_kernel']]=p['native_iq2_kernel']
for profile in d['profiles']:
    name=next(n for n in profile['prefill_counts']if 'DenseF16SsmGrid4FixedKernel<'in n)
    normalizations[name]=ssm['native_ssm_kernel']
def family(n):
    if n==p['pack_kernel']:return 'HC one-time panel preparation'
    return rules.family(normalizations.get(n,n))
try:family('deliberately unknown actual kernel')
except ValueError:pass
else:raise AssertionError('Unknown family accepted')
kernels=[];families=[];phases=[]
shape_keys=['Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z','Grid_Size_X','Grid_Size_Y','Grid_Size_Z','VGPR_Count','SGPR_Count','LDS_Block_Size','Scratch_Size']
for profile in d['profiles']:
    path=root/profile['path'];assert sha(path)==profile['sha256']==strong['artifact_hashes'][profile['path']]
    rows=list(csv.DictReader(path.open()));rows.sort(key=lambda x:(int(x['Start_Timestamp']),int(x['End_Timestamp'])))
    observed={x:[]for x in ['preparation','prefill','decode']};phase='preparation';chunks=0;decodes=0;seen=set()
    for row in rows:
        start,end=int(row['Start_Timestamp']),int(row['End_Timestamp']);assert 0<=start<end
        key=row['Agent_Id'],row['Dispatch_Id'];assert key not in seen;seen.add(key)
        if '::EmbedKernel('in row['Kernel_Name']:
            n=int(row['Grid_Size_X'])//256;assert int(row['Grid_Size_X'])%256==0 and n in [1,2048]
            if n==2048:assert phase!='decode';phase='prefill';chunks+=1
            else:assert chunks==4;phase='decode';decodes+=1
        observed[phase].append((start,end,row))
    assert chunks==4 and decodes==1
    assert rules.totals(observed['prefill'])==profile['prefill']and rules.totals(observed['decode'])==profile['decode']
    assert dict(collections.Counter(x['Kernel_Name']for _,_,x in observed['decode']))==profile['decode_counts']
    for phase,events in observed.items():
        assert events
        counts=collections.Counter();times=collections.Counter();ft=collections.Counter();fc=collections.Counter();samples=collections.defaultdict(list);geometry=collections.defaultdict(collections.Counter)
        for start,end,row in events:
            name=row['Kernel_Name'];tag=family(name);duration=end-start
            counts[name]+=1;times[name]+=duration;ft[tag]+=duration;fc[tag]+=1;samples[name].append(duration)
            geometry[name][tuple(int(row[k])for k in shape_keys)]+=1
        if phase=='prefill':assert dict(times)==profile['prefill_durations_ns']
        total=rules.totals(events);assert sum(ft.values())==sum(times.values())==total['kernel_ns']
        arm='ON'if profile['candidate']else'OFF';divisor=4 if phase=='prefill'else 1
        phases.append(dict(arm=arm,phase=phase,normalization='per2048-tokenchunk'if phase=='prefill'else'perdiagnosticstep'if phase=='decode'else'permodelpreparation',divisor=divisor,
            diagnostic_decode_steps_from_embed=decodes if phase=='decode'else None,phase_totals=total,unclassified_ns=0,unclassified_names=0,source_trace=str(path.relative_to(R)),source_sha256=sha(path)))
        for name,value in sorted(times.items(),key=lambda x:-x[1]):
            match=re.search(r'::(\w+)(?:<|\()',name);short=match[1]if match else name
            kernels.append(dict(arm=arm,phase=phase,name=name,short_name=short,family=family(name),calls=counts[name],calls_per_unit=counts[name]/divisor,
                ms_per_unit=value/divisor/1e6,share_percent=value/total['kernel_ns']*100,mean_us=value/counts[name]/1e3,
                p95_us=sorted(samples[name])[math.ceil(.95*counts[name])-1]/1e3,geometry=[dict(values=list(g),calls=c)for g,c in sorted(geometry[name].items())]))
        for tag,value in sorted(ft.items(),key=lambda x:-x[1]):families.append(dict(arm=arm,phase=phase,family=tag,ms_per_unit=value/divisor/1e6,share_percent=value/total['kernel_ns']*100,calls_per_unit=fc[tag]/divisor))
    assert sum(len(x)for x in observed.values())==len(rows)
targets=[x for x in kernels if x['arm']=='OFF'and x['phase']=='prefill']
largest=max(targets,key=lambda x:x['ms_per_unit'])
# Kernel-time ranking is measured. Source-byte ranking remains separate and
# requires the selected function/caller/tensor layout to be priced below.
out=dict(passed=True,CPU_only=True,GPU_used=False,new_model_requests=0,previous_goal_turn='progress:80011c28d shared IQ2 caller,actual host residency fix and complete original-model R677 ABBA committed',
    source_plan_sha256=sha(Q/'window-plan.json'),source_review_sha256=sha(root/'independent-review.json'),family_rule_sha256=sha(helper),
    role_normalizations=normalizations,phases=phases,families=families,kernels=kernels,largest_measured_single_prefill_target=largest,source_byte_pricing_pending=True,
    unclassified_ns=0,all_trace_rows_accounted=True,diagnostic_times_are_not_PP_TG=True,normal_R654_unchanged=True,MTP_paused=True,future_grant=False)
(H/'intake.json').write_text(json.dumps(out,indent=2)+'\n')
for name,items in [('families.csv',families),('kernels.csv',kernels)]:
    keys=[k for k in items[0]if k!='geometry']
    with(H/name).open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=keys,lineterminator='\n');w.writeheader();w.writerows({k:x[k]for k in keys}for x in items)
print(json.dumps(dict(passed=True,rows=len(kernels),families=len(families),largest_measured_single_prefill_target=largest['short_name'],ms_per_chunk=largest['ms_per_unit'],unclassified_ns=0,GPU_used=False)))
