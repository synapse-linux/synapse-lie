# SPDX-License-Identifier: MIT
"""Independent integer-nanosecond/Fraction check of every published sample/rate."""
import csv,hashlib,json
from fractions import Fraction
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');r=H/p['label'];review=read(r/'independent-review.json');x=read(H/'result.json')
receipt=R/'docs/development/validation/qwen-hc-up-panel-normal8k-r649-2026-10-31.json';v=read(receipt)
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
report=D/'HC-UP-PANEL-NORMAL8K-R649.md';text=report.read_text();sample=D/'HC-UP-PANEL-NORMAL8K-R649-SAMPLES.csv'
assert v['report_sha256']==sha(report)and v['sample_csv_sha256']==sha(sample)
strong=read(r/'strong-closure.json');assert len(strong['artifact_hashes'])==x['artifact_hashes_verified']>=150
for name,digest in strong['artifact_hashes'].items():
 f=R/p['local_inputs'][name]if name in ('qwen-control','qwen-candidate')else r/name
 assert sha(f)==digest,name
parent=read(H.parent/'r627-ssm-lds-layout-normal-preparation/build-receipt.json')
for pin in [*parent['archives'].values(),*parent['binaries'].values()]:assert sha(R/pin['path'])==pin['sha256']
for path,digest in v['source_sha256'].items():assert sha(R/path)==digest,path
for path,digest in v['evidence_sha256'].items():assert sha(R/path)==digest,path
for path,digest in v['postprocessors_sha256'].items():assert sha(R/path)==digest,path
rows=list(csv.DictReader(sample.open()));assert len(rows)==24
actual={(z['case'],int(z['context'])):z for z in rows};assert len(actual)==24
expected={}
for run in review['runs']:
 for point in run['points']:
  key=(run['case'],point['context']);expected[key]=(run,point);csvrow=actual[key]
  assert csvrow['arm']==('candidate'if run['candidate']else'control')
  assert csvrow['warmup']==str(run['predeclared_process_warmup'])and csvrow['measured']==str(run['performance_assessed'])
  assert int(csvrow['prefill_ns'])==point['prefill_ns']and int(csvrow['decode_ns'])==point['decode_ns']
  assert float(csvrow['PP'])==float(Fraction(2048*10**9,point['prefill_ns']))
  assert float(csvrow['AR'])==float(Fraction(128*10**9,point['decode_ns']))
measured=[(run,point)for run,point in expected.values()if run['performance_assessed']];assert len(measured)==16
for candidate,arm in [(False,'control'),(True,'candidate')]:
 items=[point for run,point in measured if run['candidate']is candidate];assert len(items)==8
 for label,ns,tokens in [('PP','prefill_ns',2048),('AR','decode_ns',128)]:
  value=float(Fraction(len(items)*tokens*10**9,sum(t[ns]for t in items)))
  assert value==x['aggregate'][arm][label]
assert f"{x['aggregate']['PP_delta_percent']:+.6f}%"in text
for i,row in enumerate(x['points']):
 cells=[]
 for label,ns,tokens in [('PP','prefill_ns',2048),('AR','decode_ns',128)]:
  for candidate,arm in [(False,'control'),(True,'candidate')]:
   items=[point for run,point in measured if run['candidate']is candidate and point['context']==row['context']]
   value=float(Fraction(2*tokens*10**9,sum(t[ns]for t in items)))
   assert value==row[arm][label]and f'{value:.6f}'in text
 assert review['points'][i]['context']==row['context']
 for suffix in ('a','b'):
  old=expected[('control-'+suffix,row['context'])][1]['prefill_ns'];new=expected[('candidate-'+suffix,row['context'])][1]['prefill_ns']
  assert f'{(old/new-1)*100:+.6f}%'in text
for profile in review['profiles']:
 assert profile['target_calls']==376 and profile['preparation_calls']==(96 if profile['candidate']else 0)
 assert profile['policy']['actual_image_roles']==p['loaded_image_scope_by_arm']['ON'if profile['candidate']else'OFF']
 assert profile['policy']['hc_preparation']['actual_source_inventory']==p['expected_hc_inventory']
ledger=review['profile_ledgers'][0];assert sum(ledger['kernel_delta_ns'].values())==ledger['interval_deltas_ns']['kernel_ns']
assert ledger['closure_residual_ns']==0
assert read(H/'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
assert x['actual_case_exits']==[0]*8 and x['actual_independent_review_exit']==0
assert v['normal_delivery_accepted']==x['retained_benefit_for_normal_delivery']
assert v['actual_normal_automatic_launch_verified'] and v['diagnostic_HC_override_used']is False
assert v['same_numerical_body_full256K']=='R647'and not v['fresh_normal256K_curve']and v['goal_complete']is False
out=dict(passed=True,CPU_only=True,new_GPU_work=False,all24samples_exact=True,all4context_means_exact=True,
 all8PPpairs_published=True,warmups_excluded_from_measured_rates=True,all_actual_hashes_and_exact_replay=True,
 model_launch_preparation_and_inventory_verified=True,profile_timing_closure_ns=0,
 report_and_receipt_bindings_exact=True,normal_default_changed=False,goal_complete=False)
(H/'publication-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
