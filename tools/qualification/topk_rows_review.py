# SPDX-License-Identifier: MIT
"""Bounded saved QSA row review, no neural forward and no quality assertion."""
import hashlib
import json
import math
import struct
from pathlib import Path
from topk_repeat_review import check_row

def require(x,message):
    if not x:raise ValueError(message)

def read_rows(root,expected):
    root=Path(root)
    meta=json.loads((root/'observer.json').read_bytes())
    require(meta==dict(passed=True,records=expected,pending=False,graph_callback_installed=False,original_outputs_written=False),'observer_incomplete')
    require(len(list(root.glob('row-*.json')))==expected,'row_count')
    result=[]
    for ordinal in range(expected):
        row=json.loads((root/f'row-{ordinal:03}.json').read_bytes())
        n,k,t=row['cols'],row['k'],row['rows']
        require(row['ordinal']==ordinal and 1<=n<=32768 and k==min(n,2051) and 1<=t<=2048 and row['layer']in range(3,48,4),'row_geometry')
        require(row['score_offset']>=(t-1)*n*4 and row['id_offset']>=(t-1)*k*4,'row_offsets')
        scores_raw=(root/f'row-{ordinal:03}-scores.f32').read_bytes();ids_raw=(root/f'row-{ordinal:03}-ids.i32').read_bytes()
        require(len(scores_raw)==n*4 and len(ids_raw)==k*4,'row_bytes')
        scores=struct.unpack('<'+str(n)+'f',scores_raw);ids=struct.unpack('<'+str(k)+'i',ids_raw)
        require(all(math.isfinite(x)or x==float('-inf')for x in scores),'nonfinite_score')
        bound=check_row(scores,ids,k)
        require(math.isfinite(bound['cutoff']),'nonfinite_cutoff')
        selected=struct.pack('<'+str(k)+'i',*sorted(ids))
        result.append(dict(**row,**bound,cutoff_tie_is_partial=0<bound['selected_equal']<bound['equal'],
            score_sha256=hashlib.sha256(scores_raw).hexdigest(),membership_sha256=hashlib.sha256(selected).hexdigest(),
            selected_order_sha256=hashlib.sha256(ids_raw).hexdigest()))
    return result

def smoke(root,original):
    rows=read_rows(root,80);original=Path(original)
    for ordinal,row in enumerate(rows):
        case=ordinal//16+1;repeat=ordinal%16
        meta=json.loads((original/f'case-{case}.json').read_bytes());n,k,t=meta['cols'],meta['k'],meta['rows']
        require([row['cols'],row['k'],row['rows']]==[n,k,t],'smoke_geometry')
        src=(original/f'case-{case}-input.f32').read_bytes()[-n*4:]
        out=(original/f'case-{case}-repeat-{repeat}.i32').read_bytes()[-k*4:]
        require(src==(Path(root)/f'row-{ordinal:03}-scores.f32').read_bytes(),'smoke_score_copy')
        require(out==(Path(root)/f'row-{ordinal:03}-ids.i32').read_bytes(),'smoke_ID_copy')
    return dict(passed=True,rows=80,last_row_copies_exact=True,model_inference=False)

def model(root):
    rows=read_rows(root,192)
    for index,row in enumerate(rows):
        batch,layer=divmod(index,12)
        require(row['layer']==3+4*layer,'layer_order')
        require(row['rows']==(464 if batch==15 else 2048),'batch_rows')
        require(row['cols']>=(batch+1)*2048 if batch<15 else row['cols']>=31184,'allocated_prefix_short')
    broad=[x for x in rows if x['equal']>4 and x['cutoff_tie_is_partial']]
    return dict(passed=True,rows=rows,broad_partial_cutoff_rows=len(broad),
        last_batch_broad_partial_cutoff_rows=sum(x['ordinal']>=180 for x in broad),
        numerical_quality_claim=False,causal_fix_proven=False)
