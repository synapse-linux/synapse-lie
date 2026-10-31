# SPDX-License-Identifier: MIT
"""Independent serialized timing/sample/closure checks; no new GPU execution."""
import csv,hashlib,json,math
from fractions import Fraction
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');r=H/p['label'];x=read(H/'result.json')
receipt=read(R/'docs/development/validation/qwen-ssm-grid4-fixed-component-r651-2026-10-31.json')
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
report=D/'SSM-GRID4-FIXED-COMPONENT-R651.md';sample=D/'SSM-GRID4-FIXED-COMPONENT-R651-SAMPLES.csv'
assert receipt['report_sha256']==sha(report)and receipt['sample_csv_sha256']==sha(sample)
assert receipt['postprocessor_sha256']==sha(H/'publish-result.py')
for f,w in receipt['source_sha256'].items():assert sha(R/f)==w,f
for f,w in receipt['evidence_sha256'].items():assert sha(R/f)==w,f
assert x==receipt['result']
assert read(H/'publication-thermal/result.json')['exit_code']==read(H/'collection-replay-thermal/result.json')['exit_code']==0
q=read(r/'independent-review.json')['case_results']['numerical'];rows=list(csv.DictReader(sample.open()))
assert len(rows)==8 and [int(z['round'])for z in rows]==list(range(8))
for z,expected in zip(rows,q['timing']['pairs']):
 assert z['warmup']==str(expected['warmup'])and z['first']==('native'if expected['first']==0 else'candidate')
 assert int(z['calls'])==3
 for arm in ['native','candidate']:
  assert float(z[arm+'_graph_ms'])==expected[arm+'_ms']
  exact=Fraction(str(expected[arm+'_ms']))/3
  assert math.isclose(float(exact),float(z[arm+'_ms_per_call']),rel_tol=0,abs_tol=1e-14)
  assert f"{float(exact):.6f}"in report.read_text()
measured=rows[2:];assert all(z['warmup']=='False'for z in measured)
for arm in ['native','candidate']:
 exact=sum((Fraction(z[arm+'_graph_ms'])for z in measured),Fraction())/18
 assert math.isclose(float(exact),x['timing'][arm+'_ms_per_call'],rel_tol=0,abs_tol=1e-14)
assert all(float(z['candidate_graph_ms'])<float(z['native_graph_ms'])for z in measured)
assert x['retained_component_benefit_for_model_followup']and all(z['latency_delta_pct']<0 for z in x['order_strata'])
assert x['private_full_array_pairs']==10 and x['native_tail_control_cases']==6
assert x['minimum_gain_threshold']is None and not x['context_cutoff_fitted']
assert not x['model_inference']and not x['model_performance_assessed']and not x['normal_default_changed']
assert x['MTP_paused']and not x['goal_complete']
replay=read(H/'remote-full-array-replay.json');s=read(r/'strong-closure.json')
assert replay['artifact_hashes_verified']==s['artifact_hashes']and len(s['artifact_hashes'])==32
assert replay['full_array_cpu_replay']['case_results']['numerical']==q
assert replay['identical_to_frozen_review']and replay['artifact_hashes_reverified_after_replay']
for name,w in s['artifact_hashes'].items():
 if Path(name).name!='arrays.bin.gz':assert sha(r/name)==w,name
assert len([n for n in s['artifact_hashes']if Path(n).name=='arrays.bin.gz'])==1
assert read(H/'actual-window-driver-result.json')['actual_child_exit_code']==0
assert s['independent_review_exit_code']==0 and s['commands']==[dict(case='numerical',index=0,actual_exit_code=0)]
out=dict(passed=True,CPU_only=True,new_GPU_work=False,all8serialized_samples_verified=True,
 warmups_preserved_excluded_from_means=True,all6measured_pairs_and_both_orders_positive=True,
 actual_frozen_review_and_exact_full_array_replay_verified=True,all32hashes_bound=True,
 native_tail_controls_separate_from_private_qualification=True,normal_R648_unchanged=True,
 model_qualification_pending=True,MTP_paused=True,goal_complete=False)
(H/'publication-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
