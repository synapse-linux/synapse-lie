# SPDX-License-Identifier: MIT
"""GPU selections from saved real scores; this review performs no forward."""
import hashlib,json,math,struct
from pathlib import Path
from topk_repeat_review import check_row,require

def packet(path):
    raw=Path(path).read_bytes();require(len(raw)>=8,'packet_header')
    magic,count=struct.unpack_from('<II',raw);require(magic==0x31524b54 and 1<=count<=8,'packet_identity')
    rows=[];at=8
    for _ in range(count):
        require(at+8<=len(raw),'packet_shape');n,k=struct.unpack_from('<II',raw,at);at+=8
        require(1<=n<=32768 and 1<=k<=min(n,2051) and at+n*4<=len(raw),'packet_bounds')
        data=raw[at:at+n*4];at+=n*4;scores=struct.unpack('<'+str(n)+'f',data)
        require(all(math.isfinite(x)or x==-math.inf for x in scores)and sum(math.isfinite(x)for x in scores)>=k,'packet_values')
        rows.append((n,k,data,scores))
    require(at==len(raw),'packet_trailing');return rows

def review(root,input_path,binding):
    root=Path(root);cases=[];rows=packet(input_path)
    require(len(rows)==len(binding),'binding_count')
    for i,(n,k,data,scores)in enumerate(rows):
        require(hashlib.sha256(data).hexdigest()==binding[i]['score_sha256'],'saved_score_binding')
        meta=json.loads((root/f'case-{i}.json').read_bytes())
        require(meta==dict(cols=n,rows=32,k=k,pattern=5,repeats=16),'saved_case_metadata')
        require((root/f'case-{i}-input.f32').read_bytes()==data*32,'copied_input_changed')
        hashes=set();orders=set();matches=0;bound=None
        cutoff=sorted(scores,reverse=True)[k-1];greater={j for j,x in enumerate(scores)if x>cutoff}
        for repeat in range(16):
            raw=(root/f'case-{i}-repeat-{repeat}.i32').read_bytes();require(len(raw)==32*k*4,'selection_bytes')
            for row in range(32):
                piece=raw[row*k*4:(row+1)*k*4];ids=struct.unpack('<'+str(k)+'i',piece);picked=set(ids)
                require(len(picked)==k and all(0<=j<n for j in ids),'invalid_IDs')
                require(greater<=picked and all(scores[j]>=cutoff for j in ids),'invalid_threshold')
                if bound is None:bound=check_row(scores,ids,k)
                canonical=struct.pack('<'+str(k)+'i',*sorted(ids));pin=hashlib.sha256(canonical).hexdigest()
                hashes.add(pin);orders.add(hashlib.sha256(piece).hexdigest());matches+=pin==binding[i]['membership_sha256']
        cases.append(dict(ordinal=binding[i]['ordinal'],cols=n,k=k,bound=bound,distinct_membership_hashes=sorted(hashes),
                          distinct_raw_orders=len(orders),matches_original_capture=matches,selected_rows_checked=512))
    return dict(passed=True,cases=cases,arbitrary_tie_selection_valid=True,model_inference=False,original_query_grid_reproduced=False)

def compare(a,b):
    require(a['passed']and b['passed']and len(a['cases'])==len(b['cases']),'replay_incomplete')
    cases=[]
    for x,y in zip(a['cases'],b['cases']):
        require(all(x[k]==y[k]for k in ['ordinal','cols','k','bound']),'inputs_differ')
        cases.append(dict(ordinal=x['ordinal'],cols=x['cols'],distinct_memberships=len(set(x['distinct_membership_hashes']+y['distinct_membership_hashes'])),
                          matches_original_capture=x['matches_original_capture']+y['matches_original_capture'],selected_rows_checked=1024))
    return dict(passed=True,cases=cases,all_memberships_repeatable=all(x['distinct_memberships']==1 for x in cases),quality_cause_proven=False)
