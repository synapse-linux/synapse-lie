# SPDX-License-Identifier: MIT
"""Separate actually changed Q8 dispatch intervals in the closed R822 profiles.

Matching uses the complete normalized dispatch order, geometry and single-queue
target ordering. It is source/order inference, not captured argument addresses,
a new throughput measurement or a causal clock/cache/host-cost diagnosis.
"""
from collections import Counter, defaultdict
import copy
import csv
import hashlib
import importlib.util
import json
import os
from pathlib import Path

H=Path(__file__).resolve().parent
ROOT=H.parents[2]
E=H.parent
read=lambda p:json.loads(p.read_bytes())


def sha(path):
    with path.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def geometry(row):
    return tuple(int(row[k])for k in ('Workgroup_Size_X','Workgroup_Size_Y','Workgroup_Size_Z',
                                      'Grid_Size_X','Grid_Size_Y','Grid_Size_Z'))


def steps(path):
    events=[];seen=set()
    with path.open()as f:
        for row in csv.DictReader(f):
            key=row['Agent_Id'],row['Dispatch_Id']
            assert key not in seen;seen.add(key)
            a,b=int(row['Start_Timestamp']),int(row['End_Timestamp'])
            assert 0<=a<b
            events.append((a,b,row))
    result=[];decode=False;prefill=0
    for a,b,row in sorted(events,key=lambda v:(v[0],v[1])):
        if '::EmbedKernel('in row['Kernel_Name']:
            n=int(row['Grid_Size_X'])//256
            assert int(row['Grid_Size_X'])%256==0 and n in (1,2048)
            decode=n==1
            if decode:
                assert prefill==4;result.append([])
            else:
                assert not result;prefill+=1
        if decode:result[-1].append((a,b,row))
    assert len(result)==4
    return result


def pair(control,candidate,native,new):
    assert len(control)==len(candidate)==4
    result=[]
    for step,(a,b)in enumerate(zip(control,candidate,strict=True)):
        assert len(a)==len(b)
        def signature(v):
            return (native if v[2]['Kernel_Name']==new else v[2]['Kernel_Name'],geometry(v[2]))
        assert list(map(signature,a))==list(map(signature,b)), 'Full normalized dispatch order differs'
        queues=[set(),set()];changed=Counter();total=0
        for ordinal,(old,now)in enumerate(zip(a,b,strict=True)):
            assert old[0]<old[1]and now[0]<now[1]
            old_name,new_name=old[2]['Kernel_Name'],now[2]['Kernel_Name']
            if old_name!=native:
                assert new_name!=new
                continue
            assert new_name in(native,new)
            queues[0].add(old[2]['Queue_Id']);queues[1].add(now[2]['Queue_Id'])
            g=geometry(now[2]);assert g[:3]==(32,1,1)and g[4:]==(1,1)and g[3]%32==0
            m=g[3]//32;assert m in (128,512,2560,10240)
            modified=new_name==new
            if modified:
                changed[m]+=1
                assert m==128 or(step>0 and m in (512,2560)), 'CU outside its qualified execution route'
            result.append(dict(step=step,execution='eager'if step==0 else'captured-or-replayed',
                full_step_ordinal=ordinal,M=m,CU_selected=modified,
                control_dispatch_id=old[2]['Dispatch_Id'],candidate_dispatch_id=now[2]['Dispatch_Id'],
                control_queue=old[2]['Queue_Id'],candidate_queue=now[2]['Queue_Id'],
                control_start_ns=old[0],control_end_ns=old[1],candidate_start_ns=now[0],candidate_end_ns=now[1],
                control_duration_ns=old[1]-old[0],candidate_duration_ns=now[1]-now[0],
                delta_ns=(now[1]-now[0])-(old[1]-old[0])))
            total+=1
        assert len(queues[0])==len(queues[1])==1, 'Target ordering crosses queues'
        assert total==122
        assert dict(changed)==({128:12}if step==0 else{128:12,512:12,2560:48})
    assert len(result)==488 and sum(r['CU_selected']for r in result)==228
    return result


def main():
    assert not(H/'analysis.json').exists(),'Do not overwrite an audit'
    assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
    prior=E/'r822-q8-compatible-model256k'
    p=read(prior/'window-plan.json');r=prior/p['label'];v=read(prior/'verification.json')
    assert v['passed']and v['external_passed']
    for name,key in [('strong-closure.json','strong_sha256'),('release.json','release_sha256')]:assert sha(r/name)==v[key]
    strong=read(r/'strong-closure.json');review=read(r/'independent-review.json');result=read(prior/'result.json')
    assert review['passed']and sha(r/'independent-review.json')==strong['artifact_hashes']['independent-review.json']
    source=r/'profile-review.py';assert sha(source)==p['staged_sha256']['profile-review.py']
    spec=importlib.util.spec_from_file_location('unchanged_R822_profile_reader',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    profiles=[];inputs={}
    for i,record in enumerate(review['profiles']):
        path=r/record['path'];assert sha(path)==record['sha256']==strong['artifact_hashes'][record['path']]
        # The unchanged reader returns integer shape-map keys; the saved JSON
        # represents those keys as strings. Compare the exact JSON data model.
        replay=json.loads(json.dumps(module.trace_check(path,bool(i),p,8192)))
        assert all(value==record[key]for key,value in replay.items()if key!='path')
        inputs[str(path.relative_to(ROOT))]=sha(path);profiles.append(steps(path))
    rows=pair(*profiles,p['native_kernel'],p['candidate_kernel'])
    changed=sum(x['delta_ns']for x in rows if x['CU_selected'])
    unchanged=sum(x['delta_ns']for x in rows if not x['CU_selected'])
    ledger=result['complete_signed_profile_ledgers']['decode']
    target=ledger['kernel_delta_ns']['Original generic Q8 WGP/selective-CU operator']
    total=ledger['interval_deltas_ns']['kernel_ns']
    other=total-target
    assert changed+unchanged==target==71213
    assert changed+unchanged+other==total==2865
    assert total+ledger['interval_deltas_ns']['gap_ns']-ledger['interval_deltas_ns']['overlap_ns']==ledger['interval_deltas_ns']['span_ns']
    groups=defaultdict(list)
    for row in rows:groups[row['CU_selected'],row['M'],row['execution']].append(row)
    cells=[]
    for (selected,m,execution),values in sorted(groups.items()):
        old=sum(x['control_duration_ns']for x in values);new_time=sum(x['candidate_duration_ns']for x in values)
        cells.append(dict(CU_selected=selected,M=m,execution=execution,calls=len(values),
            control_ns=old,candidate_ns=new_time,delta_ns=new_time-old,
            latency_delta_percent=100*(new_time/old-1),
            control_ns_per_call=old/len(values),candidate_ns_per_call=new_time/len(values)))
    refused=[]
    def reject(name,a,b):
        try:pair(a,b,p['native_kernel'],p['candidate_kernel'])
        except(AssertionError,ValueError,KeyError):refused.append(name)
        else:raise AssertionError('Accepted corrupt call matching: '+name)
    old,new=profiles
    for name in ('missing-step','missing-call','unknown-kernel','changed-grid','reordered-distinct-events','mixed-target-queue','nonpositive-duration','unqualified-CU-M10240','omitted-CU','unexpected-CU-eager-M512'):
        a,b=copy.deepcopy(old),copy.deepcopy(new)
        indices=[i for i,x in enumerate(b[0])if x[2]['Kernel_Name']in(p['native_kernel'],p['candidate_kernel'])]
        first=indices[0]
        if name=='missing-step':b.pop()
        elif name=='missing-call':b[0].pop(first)
        elif name=='unknown-kernel':b[0][first][2]['Kernel_Name']='unknown-kernel'
        elif name=='changed-grid':b[0][first][2]['Grid_Size_X']=str(int(b[0][first][2]['Grid_Size_X'])+32)
        elif name=='reordered-distinct-events':b[0][0],b[0][first]=b[0][first],b[0][0]
        elif name=='mixed-target-queue':b[0][first][2]['Queue_Id']='foreign-queue'
        elif name=='nonpositive-duration':t=b[0][first];b[0][first]=(t[1],t[1],t[2])
        else:
            if name=='unqualified-CU-M10240':which=next(i for i in indices if int(b[0][i][2]['Grid_Size_X'])//32==10240)
            elif name=='omitted-CU':which=next(i for i in indices if b[0][i][2]['Kernel_Name']==p['candidate_kernel'])
            else:which=next(i for i in indices if int(b[0][i][2]['Grid_Size_X'])//32==512)
            b[0][which][2]['Kernel_Name']=p['native_kernel']if name=='omitted-CU'else p['candidate_kernel']
        reject(name,a,b)
    assert len(refused)==10
    for filename,data in [('paired-dispatches.csv',rows),('shape-route-cells.csv',cells)]:
        with(H/filename).open('x',newline='')as f:
            writer=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n');writer.writeheader();writer.writerows(data)
    for path in [prior/'window-plan.json',prior/'verification.json',prior/'result.json',r/'independent-review.json',r/'strong-closure.json',r/'release.json',source]:inputs[str(path.relative_to(ROOT))]=sha(path)
    findings=dict(passed=True,CPU_only=True,source_sha256=sha(Path(__file__)),input_sha256=inputs,
        complete_saved_profile_replays=2,complete_order_match_dispatches=[len(s)for s in old],
        actual_forward_divisor=4,all_generic_Q8_pairs=488,changed_CU_pairs=228,unchanged_generic_Q8_pairs=260,
        changed_CU_delta_ns=changed,unchanged_generic_Q8_delta_ns=unchanged,all_generic_Q8_delta_ns=target,
        all_other_decode_delta_ns=other,all_decode_kernel_delta_ns=total,
        decode_gap_delta_ns=ledger['interval_deltas_ns']['gap_ns'],decode_span_delta_ns=ledger['interval_deltas_ns']['span_ns'],
        kernel_and_span_closure_residual_ns=0,cells=cells,negative_controls=refused,
        unchanged_model_result=result['decision'],unchanged_AR_delta_percent=result['aggregate']['AR']['delta_percent'],
        attribution_scope='Matched saved source/queue/order inference; no captured argument or operand address identity',
        component_positive_cases_remain_retained=True,causal_clock_cache_or_host_cost_established=False,
        next_priority='Do not repeat the generic-CU model window unchanged or fit a selector to these two profiles. Retain all component/route positives; prioritize the already prepared HC prefill candidate and a genuinely distinct priced dominant-Q8 hypothesis.',
        GPU_started=False,Mini_R848_changed=False,new_kernel_or_selector=False,future_grant=False)
    (H/'analysis.json').write_text(json.dumps(findings,indent=2)+'\n')
    print(json.dumps({k:v for k,v in findings.items()if k not in('input_sha256','cells')}))


if __name__=='__main__':main()
