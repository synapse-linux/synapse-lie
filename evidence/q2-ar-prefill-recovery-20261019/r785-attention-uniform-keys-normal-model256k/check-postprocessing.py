# SPDX-License-Identifier: MIT
"""Check future postprocessing against closed R720, never active R785 outputs."""
import copy,hashlib,importlib.util,json,math,os
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;P=E/'r720-attention-tagged-normal-model256k'
assert all(os.environ.get(k)=='-1'for k in ('ROCR_VISIBLE_DEVICES','HIP_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
plan=read(P/'window-plan.json');root=P/plan['label'];strong=read(root/'strong-closure.json')
assert read(P/'publication-verification.json')['passed']and read(P/'verification.json')['passed']
assert sha(root/'independent-review.json')==strong['artifact_hashes']['independent-review.json']
review=read(root/'independent-review.json');saved=read(P/'result.json');assert review['passed']and saved['passed']
source=R/'tools/qualification/model_walk_rates.py'
spec=importlib.util.spec_from_file_location('rates',source);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
actual=m.summarize(review['runs'],plan['depths'])
def equal(a,b):
 assert math.isclose(a,b,rel_tol=1e-13,abs_tol=1e-10),(a,b)
for phase in ['PP','AR']:
 for key in ['control_tps','candidate_tps','delta_percent']:equal(actual['aggregate'][phase][key],saved['aggregate'][phase][key])
 for key in ['a','b']:equal(actual['order_pair_delta_percent'][phase][key],saved['order_pair_delta_percent'][phase][key])
for got,want in zip(actual['per_context'],saved['per_context'],strict=True):
 assert got['context']==want['context']
 for phase in ['PP','AR']:
  for arm in ['control','candidate']:equal(got[arm][phase],want[arm][phase])
  equal(got[phase+'_delta_percent'],want[phase+'_delta_percent'])
assert actual['context_orders']==saved['context_orders']
assert actual['context_order_sign_counts']==saved['context_order_sign_counts']
assert actual['raw_warmup_and_measured_samples']==768 and actual['measured_samples']==512
reject=[]
def refuse(label,runs,depths):
 try:m.summarize(runs,depths)
 except(ValueError,KeyError):reject.append(label)
 else:raise AssertionError('Invalid calculator input accepted: '+label)
for key,value in [('candidate',False),('performance_assessed',True),('predeclared_process_warmup',False)]:
 rows=copy.deepcopy(review['runs']);rows[1][key]=value;refuse('wrong-warmup-'+key,rows,plan['depths'])
for value in [0,-1,True,1.0,None]:
 rows=copy.deepcopy(review['runs']);rows[2]['points'][4]['prefill_ns']=value;refuse('bad-prefill-duration-'+repr(value),rows,plan['depths'])
for key in ['prefill_ns','decode_ns']:
 rows=copy.deepcopy(review['runs']);del rows[3]['points'][4][key];refuse('missing-'+key,rows,plan['depths'])
rows=copy.deepcopy(review['runs']);rows[3]['points'].pop();refuse('missing-long-context',rows,plan['depths'])
rows=copy.deepcopy(review['runs']);rows[4]['points'][4]['context']=2048;refuse('duplicate-context',rows,plan['depths'])
rows=copy.deepcopy(review['runs']);rows[2],rows[3]=rows[3],rows[2];refuse('wrong-ABBA-order',rows,plan['depths'])
refuse('missing-command',review['runs'][:-1],plan['depths']);refuse('fitted-frontier-subset',review['runs'],plan['depths'][::2])
# Independent unequal-duration witness distinguishes total-time rate from a
# mean of per-point rates. It also checks all9positive/negative/tie sign pairs.
small=[]
for case in m.CASES:
 warm=case.endswith('warmup');small.append(dict(case=case,candidate=case.startswith('candidate'),performance_assessed=not warm,predeclared_process_warmup=warm,points=[dict(context=n,prefill_ns=t,decode_ns=t)for n,t in [(2048,10**9),(4096,9*10**9)]]))
x=m.summarize(small,[2048,4096]);equal(x['aggregate']['PP']['control_tps'],409.6)
assert x['aggregate']['PP']['control_tps']!=(2048+2048/9)/2
signs=[]
for a in [-1,0,1]:
 for b in [-1,0,1]:
  rows=copy.deepcopy(small)
  for suffix,sign in [('a',a),('b',b)]:
   for row in rows:
    if row['case']=='candidate-'+suffix:
     for point in row['points']:point['prefill_ns']=point['decode_ns']=point['prefill_ns']-sign
  got=m.summarize(rows,[2048,4096]);first=got['context_orders'][0]
  assert first['AB']['PP_sign']==a and first['BA']['PP_sign']==b
  signs.append([a,b])
record=dict(passed=True,CPU_only=True,GPU_used=False,current_R785_model_results_read=False,
 closed_reference='R720',reference_review_sha256=sha(root/'independent-review.json'),
 all128_context_rates_and_orders_match=True,all768_samples_accounted=True,
 unequal_duration_rate_witness=True,all9_order_sign_pairs=signs,negative_controls=reject,
 source_sha256={str(source.relative_to(R)):sha(source),str(Path(__file__).relative_to(R)):sha(Path(__file__)),str((H/'analyze-result.py').relative_to(R)):sha(H/'analyze-result.py'),str((H/'per-call-attribution.py').relative_to(R)):sha(H/'per-call-attribution.py'),str((H/'publish-result.py').relative_to(R)):sha(H/'publish-result.py')},
 new_model_qualification=False)
(H/'postprocessing-checks.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(dict(passed=True,CPU_only=True,GPU_used=False,negative_controls=len(reject),closed_contexts=128,current_model_outputs_read=False)))
