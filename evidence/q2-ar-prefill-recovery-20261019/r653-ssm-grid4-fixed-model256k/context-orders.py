# SPDX-License-Identifier: MIT
"""All signed context/order strata from saved integer model timings."""
import csv,hashlib,json
from fractions import Fraction
from pathlib import Path
H=Path(__file__).resolve().parent
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def context_orders(runs,depths):
    measured=[x for x in runs if x['performance_assessed']]
    assert [x['case'] for x in measured]==['control-a','candidate-a','candidate-b','control-b']
    assert all([p['context'] for p in x['points']]==depths for x in measured)
    output=[]
    for i,context in enumerate(depths):
        row=dict(context=context)
        for suffix,label in [('a','AB'),('b','BA')]:
            old=next(x for x in measured if x['case']=='control-'+suffix)['points'][i]
            new=next(x for x in measured if x['case']=='candidate-'+suffix)['points'][i]
            group={}
            for phase,key in [('PP','prefill_ns'),('AR','decode_ns')]:
                a,b=old[key],new[key]
                assert type(a) is int and type(b) is int and a>0 and b>0
                group[phase+'_control_ns']=a;group[phase+'_candidate_ns']=b
                group[phase+'_delta_percent']=float(100*(Fraction(a,b)-1))
                group[phase+'_sign']=(a>b)-(a<b)
            row[label]=group
        output.append(row)
    return output
def sign_counts(rows,phase):
    counts=dict(both_positive=0,both_negative=0,opposed=0,includes_tie=0)
    for row in rows:
        a,b=row['AB'][phase+'_sign'],row['BA'][phase+'_sign']
        if a==b==1:counts['both_positive']+=1
        elif a==b==-1:counts['both_negative']+=1
        elif a*b<0:counts['opposed']+=1
        else:counts['includes_tie']+=1
    assert sum(counts.values())==len(rows)
    return counts
def main():
    p=json.loads((H/'window-plan.json').read_bytes());root=H/p['label']
    verification=json.loads((H/'verification.json').read_bytes())
    replay=json.loads((H/'independent-exact-CPU-replay.json').read_bytes())
    strong=json.loads((root/'strong-closure.json').read_bytes())
    assert verification['passed'] and replay['saved_review_exactly_reproduced']
    assert sha(root/'independent-review.json')==strong['artifact_hashes']['independent-review.json']
    review=json.loads((root/'independent-review.json').read_bytes())
    rows=context_orders(review['runs'],p['depths']);assert len(rows)==128
    result=dict(passed=True,CPU_only=True,new_GPU_work=False,source_review_sha256=sha(root/'independent-review.json'),
        plan_sha256=sha(H/'window-plan.json'),rows=rows,
        PP_sign_counts=sign_counts(rows,'PP'),AR_sign_counts=sign_counts(rows,'AR'),
        arbitrary_gain_floor=None,posthoc_context_cutoff=False)
    (H/'context-orders.json').write_text(json.dumps(result,indent=2)+'\n')
    fields=['context']+[order+'_'+key for order in ['AB','BA'] for key in rows[0][order]]
    with (H/'context-orders.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');writer.writeheader()
        for row in rows:
            flat=dict(context=row['context'])
            for order in ['AB','BA']:flat.update({order+'_'+k:v for k,v in row[order].items()})
            writer.writerow(flat)
    print(json.dumps(dict(passed=True,contexts=len(rows),PP_sign_counts=result['PP_sign_counts'],AR_sign_counts=result['AR_sign_counts'])))
if __name__=='__main__':main()
