# SPDX-License-Identifier: MIT
"""Review synthetic saved selections. Arbitrary tie membership is API-valid.

Membership and raw ordering are reported separately. Neither is a model-quality
verdict. Inputs and outputs remain private, only hashes/counts are returned.
"""
import hashlib
import json
import struct
from pathlib import Path

SHAPES=[(16,4,5,0),(31184,32,2051,0),(31184,32,2051,1),
        (31184,32,2051,2),(31184,32,2051,3),(31184,32,2051,4)]
REPEATS=16

def require(value,message):
    if not value:raise ValueError(message)

def values(s,row):
    n,_,_,pattern=s
    out=[]
    for col in range(n):
        if pattern==0:v=n-col
        elif pattern==3:v=0
        else:
            pos=(col%4)*(n//4)+col//4 if pattern==4 else col
            if pattern==2 and pos>=n-4+row%4:v=float('-inf')
            elif pattern==2 and pos>=n-4:v=1.e9
            else:v=n//4-pos//4
        out.append(float(v))
    return out

def check_row(scores,selected,k):
    n=len(scores)
    require(len(selected)==k and len(set(selected))==k,'duplicate_or_short_selection')
    require(all(0<=x<n for x in selected),'index_out_of_range')
    cutoff=sorted(scores,reverse=True)[k-1]
    picked=set(selected)
    require(all(scores[x]>=cutoff for x in selected),'below_cutoff')
    require(all(i in picked for i,x in enumerate(scores) if x>cutoff),'missing_strictly_greater')
    return dict(cutoff=cutoff,greater=sum(x>cutoff for x in scores),
                equal=sum(x==cutoff for x in scores),selected_equal=sum(scores[x]==cutoff for x in selected))

def review(root):
    root=Path(root);cases=[]
    for case,s in enumerate(SHAPES):
        n,rows,k,pattern=s
        meta=json.loads((root/f'case-{case}.json').read_bytes())
        require(meta==dict(cols=n,rows=rows,k=k,pattern=pattern,repeats=REPEATS),'metadata_changed')
        inputs=(root/f'case-{case}-input.f32').read_bytes()
        expected=b''.join(struct.pack('<'+str(n)+'f',*values(s,row)) for row in range(rows))
        require(inputs==expected,'synthetic_input_changed')
        scores=[values(s,row)for row in range(rows)]
        # Validate each saved row against an independent sorted-value threshold.
        raw=[[]for _ in range(rows)];members=[[]for _ in range(rows)];bounds=[]
        for repeat in range(REPEATS):
            data=(root/f'case-{case}-repeat-{repeat}.i32').read_bytes()
            require(len(data)==rows*k*4,'output_size')
            for row in range(rows):
                piece=data[row*k*4:(row+1)*k*4]
                selected=struct.unpack('<'+str(k)+'i',piece)
                bound=check_row(scores[row],selected,k)
                if repeat==0:bounds.append(bound)
                raw[row].append(hashlib.sha256(piece).hexdigest())
                canonical=struct.pack('<'+str(k)+'i',*sorted(selected))
                members[row].append(hashlib.sha256(canonical).hexdigest())
        cases.append(dict(case=case,shape=list(s),input_sha256=hashlib.sha256(inputs).hexdigest(),
            bounds=bounds,raw_hashes=raw,membership_hashes=members,
            raw_order_changed_rows=sum(len(set(x))>1 for x in raw),
            membership_changed_rows=sum(len(set(x))>1 for x in members)))
    return dict(passed=True,valid_selections=True,cases=cases,model_quality_claim=False,
                actual_failed_prefix_membership_observed=False)

def compare(a,b):
    require(a['passed']and b['passed'],'incomplete_process')
    require(len(a['cases'])==len(b['cases'])==len(SHAPES),'case_count')
    results=[]
    for x,y in zip(a['cases'],b['cases']):
        require(x['shape']==y['shape']and x['input_sha256']==y['input_sha256']and x['bounds']==y['bounds'],'process_inputs_differ')
        rows=[len(set(p+q)) for p,q in zip(x['membership_hashes'],y['membership_hashes'])]
        if x['shape'][3]==0:require(all(v==1 for v in rows),'unique_value_membership_changed')
        results.append(dict(case=x['case'],membership_changed_rows=sum(v>1 for v in rows),
                            distinct_memberships_per_row=rows))
    return dict(passed=True,cases=results,membership_repeatable=all(x['membership_changed_rows']==0 for x in results),
                arbitrary_tie_selection_is_valid=True,quality_cause_proven=False)
