# SPDX-License-Identifier: MIT
"""Summarize the two predeclared native regimes,without fitting a cutoff."""
import csv,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent
DEPTHS=list(range(2048,262145,2048))
CASES=('control-warmup','candidate-warmup','control-a','candidate-a','candidate-b','control-b')
LATE_START=65536
def summarize(rows):
 assert len(rows)==768
 keyed={}
 for row in rows:
  name=row['case'];assert name in CASES
  depth=int(row['context']);assert str(depth)==row['context']and depth in DEPTHS
  key=name,depth;assert key not in keyed
  assert row['arm']==('candidate'if name.startswith('candidate')else'control')
  assert row['warmup']==str(name.endswith('warmup'))
  assert row['measured']==str(not name.endswith('warmup'))
  for field in ('prefill_ns','decode_ns'):
   text=row[field];assert isinstance(text,str)and text.isascii()and text.isdecimal()and int(text)>0
  keyed[key]=row
 assert set(keyed)=={(case,depth)for case in CASES for depth in DEPTHS}
 output=[]
 for label,depths in [('unchanged-earlier-prefix',DEPTHS[:32]),('late-V-eligible',DEPTHS[32:])]:
  assert len(depths)==(32 if label=='unchanged-earlier-prefix'else 96)
  sums={case:{field:sum(int(keyed[case,depth][field])for depth in depths)
   for field in ('prefill_ns','decode_ns')}for case in CASES if not case.endswith('warmup')}
  arms={}
  for arm in ('control','candidate'):
   times={field:sum(sums[arm+'-'+order][field]for order in ('a','b'))for field in ('prefill_ns','decode_ns')}
   arms[arm]=dict(PP=len(depths)*2*2048e9/times['prefill_ns'],AR=len(depths)*2*128e9/times['decode_ns'],
    prefill_ns=times['prefill_ns'],decode_ns=times['decode_ns'],samples=len(depths)*2)
  orders=[]
  for order in ('a','b'):
   a,b=sums['control-'+order],sums['candidate-'+order]
   orders.append(dict(order='AB'if order=='a'else'BA',
    PP_delta_percent=(a['prefill_ns']/b['prefill_ns']-1)*100,
    AR_delta_percent=(a['decode_ns']/b['decode_ns']-1)*100))
  output.append(dict(region=label,first_frontier=depths[0],last_frontier=depths[-1],
   contexts=len(depths),arms=arms,orders=orders,
   PP_delta_percent=(arms['candidate']['PP']/arms['control']['PP']-1)*100,
   AR_delta_percent=(arms['candidate']['AR']/arms['control']['AR']-1)*100))
 for arm in ('control','candidate'):
  for field in ('prefill_ns','decode_ns'):
   assert sum(r['arms'][arm][field]for r in output)==sum(int(v[field])for(k,depth),v in keyed.items()if k in (arm+'-a',arm+'-b'))
 return dict(regions=output,measured_samples=512,warmup_samples=256,
  existing_native_late_start=LATE_START,first_eligible_frontier=LATE_START+2048,
  context_cutoff_fitted=False,minimum_gain_floor=None,
  early_values_used_to_renormalize_late_measurements=False,
  causal_gain_proven=False,normal_admission=False)
def main():
 read=lambda p:json.loads(p.read_bytes())
 verification=read(H/'verification.json');replay=read(H/'independent-exact-CPU-replay.json');result=read(H/'result.json');plan=read(H/'window-plan.json')
 assert verification['passed']and verification['external_passed']and replay['passed']and result['passed']
 assert replay['saved_review_exactly_reproduced']
 assert plan['expected_attention_dispatch_counts']['late_start']==LATE_START
 assert plan['expected_attention_dispatch_counts']['first_late_frontier']==LATE_START+2048
 assert result['plan_sha256']==hashlib.sha256((H/'window-plan.json').read_bytes()).hexdigest()
 with(H/'samples.csv').open()as f:rows=list(csv.DictReader(f))
 out=dict(passed=True,GPU_used=False,actual_saved_R641_results=True,**summarize(rows))
 out['samples_sha256']=hashlib.sha256((H/'samples.csv').read_bytes()).hexdigest()
 (H/'region-summary.json').write_text(json.dumps(out,indent=2)+'\n')
 print(json.dumps(out))
if __name__=='__main__':main()
