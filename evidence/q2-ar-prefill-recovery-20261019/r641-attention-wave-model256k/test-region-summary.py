# SPDX-License-Identifier: MIT
"""Test the region arithmetic on saved historical data,never current results."""
import copy,csv,hashlib,importlib.util,json,math
from pathlib import Path
H=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('region_metrics',H/'region-summary.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
old=H.parent/'r636-q2-code-global32-model256k';receipt=json.loads((H.parents[2]/'docs/development/validation/qwen-q2-code-global32-model256k-r636-2026-10-30.json').read_text())
samples=old/'samples.csv';public=next(k for k in receipt['performance_files_sha256']if k.endswith('-SAMPLES.csv'))
assert hashlib.sha256(samples.read_bytes()).hexdigest()==receipt['performance_files_sha256'][public]
with samples.open()as f:rows=list(csv.DictReader(f))
out=m.summarize(rows);assert [r['contexts']for r in out['regions']]==[32,96]
assert out['regions'][0]['last_frontier']==65536 and out['regions'][1]['first_frontier']==67584
for region in out['regions']:
 for arm in ('control','candidate'):
  selected=[r for r in rows if r['arm']==arm and r['measured']=='True'and region['first_frontier']<=int(r['context'])<=region['last_frontier']]
  for metric,tokens,field in [('PP',2048,'prefill_ns'),('AR',128,'decode_ns')]:
   expected=len(selected)*tokens*1e9/sum(int(x[field])for x in selected)
   assert math.isclose(region['arms'][arm][metric],expected,abs_tol=1e-10)
# Unmeasured process warmups must never change the reported regions.
changed=copy.deepcopy(rows)
for row in changed:
 if row['warmup']=='True':
  for field in ('prefill_ns','decode_ns'):row[field]=str(int(row[field])*1000)
assert m.summarize(changed)==out
refused=[]
for kind in ('missing-row','duplicate-frontier','wrong-arm','wrong-warmup','wrong-measured','unknown-case','zero-time','negative-time','boolean-time','nonfinite-time'):
 broken=copy.deepcopy(rows)
 if kind=='missing-row':broken.pop()
 elif kind=='duplicate-frontier':broken[1]['context']=broken[0]['context']
 elif kind=='wrong-arm':broken[0]['arm']='candidate'
 elif kind=='wrong-warmup':broken[0]['warmup']='False'
 elif kind=='wrong-measured':broken[0]['measured']='True'
 elif kind=='unknown-case':broken[0]['case']='other'
 elif kind=='zero-time':broken[256]['prefill_ns']='0'
 elif kind=='negative-time':broken[256]['prefill_ns']='-1'
 elif kind=='boolean-time':broken[256]['decode_ns']='True'
 else:broken[256]['decode_ns']='inf'
 try:m.summarize(broken)
 except (AssertionError,ValueError,TypeError):refused.append(kind)
 else:raise AssertionError('Malformed region report accepted: '+kind)
result=dict(passed=True,GPU_used=False,performance_assessed=False,new_R641_performance_result=False,
 historical_samples=768,regions_checked=2,rejecting_controls=refused,
 changed_warmup_times_do_not_affect_regions=True,no_posthoc_cutoff_or_renormalization=True,
 source_sha256=hashlib.sha256((H/'region-summary.py').read_bytes()).hexdigest())
(H/'region-summary-CPU-controls.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
