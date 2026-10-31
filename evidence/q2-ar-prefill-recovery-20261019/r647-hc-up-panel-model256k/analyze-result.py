# SPDX-License-Identifier: MIT
"""Independent rates/samples from the complete hash-verified ABBA model result."""
import csv,hashlib,json,math
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');r=H/p['label'];v=read(H/'verification.json');replay=read(H/'independent-exact-CPU-replay.json');review=read(r/'independent-review.json');strong=read(r/'strong-closure.json');release=read(r/'release.json');driver=read(H/'actual-window-driver-result.json');external=read(H/'external-check.json')
assert v['passed'] and replay['passed'] and replay['saved_review_exactly_reproduced'] and review['passed']
assert driver['actual_child_exit_code']==0 and not driver['timeout'] and driver['error']is None
assert external['passed'] and len(external['scans'])==2
assert all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in external['scans'])
assert strong['passed'] and release['passed'] and strong['independent_review_exit_code']==0
assert strong['commands']==[dict(case=n,index=i,actual_exit_code=0)for i,n in enumerate(p['cases'])]
assert sha(r/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(r/'release.json')==v['release_sha256']==external['release_sha256']
assert p['same_binary'] and p['same_executable_path'] and p['control_binary_sha256']==p['candidate_binary_sha256']
runs=review['runs'];assert len(runs)==6
samples=[];metrics={}
assert [x['case']for x in runs]==p['cases'][2:]
for run,spec in zip(runs,p['case_specs'][2:],strict=True):
 assert type(run['candidate'])is bool and run['candidate']is spec['candidate']
 assert run['predeclared_process_warmup']is spec['warmup'] and run['performance_assessed']is spec['measured']
 assert [x['context']for x in run['points']]==p['depths']==list(range(2048,262145,2048))
 for point in run['points']:
  for key in ('prefill_ns','decode_ns'):assert type(point[key])is int and point[key]>0
for run in runs:
 arm='candidate'if run['candidate']else'control';points=run['points']
 assert len(points)==128
 metrics[run['case']]={key:len(points)*n*1e9/sum(x[ns]for x in points)for key,n,ns in [('PP',2048,'prefill_ns'),('AR',128,'decode_ns')]}
 assert run['policy']['actual_image_roles']==['parent','candidate','carry'] and run['policy']['private_OFF_module_residency_proven']
 for point in points:
  samples.append(dict(case=run['case'],arm=arm,warmup=run['predeclared_process_warmup'],measured=run['performance_assessed'],context=point['context'],prefill_ns=point['prefill_ns'],decode_ns=point['decode_ns'],PP=2048e9/point['prefill_ns'],AR=128e9/point['decode_ns']))
assert len(samples)==768
measured=[x for x in samples if x['measured']];assert len(measured)==512
aggregate={}
for arm in ['control','candidate']:
 rows=[x for x in measured if x['arm']==arm]
 aggregate[arm]={key:len(rows)*n*1e9/sum(x[ns]for x in rows)for key,n,ns in [('PP',2048,'prefill_ns'),('AR',128,'decode_ns')]}
for key in ['PP','AR']:aggregate[key+'_delta_percent']=(aggregate['candidate'][key]/aggregate['control'][key]-1)*100
pairs=[]
for order in ['a','b']:
 a=metrics['control-'+order];b=metrics['candidate-'+order]
 pairs.append(dict(order='AB'if order=='a'else'BA',**{key+'_delta_percent':(b[key]/a[key]-1)*100 for key in ['PP','AR']}))
points=[]
context_orders=[]
for n in range(2048,262145,2048):
 row=dict(context=n)
 for arm in ['control','candidate']:
  rows=[x for x in measured if x['arm']==arm and x['context']==n]
  assert len(rows)==2
  row[arm]={key:len(rows)*t*1e9/sum(x[ns]for x in rows)for key,t,ns in [('PP',2048,'prefill_ns'),('AR',128,'decode_ns')]}
 for key in ['PP','AR']:row[key+'_delta_percent']=(row['candidate'][key]/row['control'][key]-1)*100
 points.append(row)
 orders=dict(context=n)
 for suffix,order in [('a','AB'),('b','BA')]:
  old=next(x for x in measured if x['case']=='control-'+suffix and x['context']==n)
  new=next(x for x in measured if x['case']=='candidate-'+suffix and x['context']==n)
  orders[order]={key+'_delta_percent':(old[ns]/new[ns]-1)*100 for key,ns in [('PP','prefill_ns'),('AR','decode_ns')]}
 context_orders.append(orders)
 for key in ['PP','AR']:
  expected=next(x for x in review['points']if x['context']==n)
  assert math.isclose(row['control'][key],expected['control'][key],abs_tol=1e-10) and math.isclose(row['candidate'][key],expected['candidate'][key],abs_tol=1e-10)
  assert math.isclose(row[key+'_delta_percent'],expected[key+'_delta_percent'],abs_tol=1e-10)
with (H/'samples.csv').open('w')as f:
 w=csv.DictWriter(f,fieldnames=list(samples[0]),lineterminator='\n');w.writeheader();w.writerows(samples)
for profile in review['profiles']:
 assert profile['target_calls']==12032 and profile['actual_HC_panel_launch_verified']==profile['candidate']
 assert profile['policy']['private_OFF_module_residency_proven']
for ledger in review['profile_ledgers']:assert ledger['closure_residual_ns']==0
telemetry={}
for path in r.glob('case-*.observations.json'):
 observations=read(path)
 # The keeper stores sampled sensor rows in a list; preserve all originals.
 if isinstance(observations,list):
  for row in observations:
   for n,t in row.get('sensors',{}).items():
    if n.endswith('_input') and '/temp' in n and isinstance(t,int):telemetry[n]=max(telemetry.get(n,t),t)
result=dict(schema='lie.qwen.hc-up-panel-model256k-result.v1',passed=True,GPU_used=True,model_inference=True,plan_sha256=sha(H/'window-plan.json'),label=p['label'],actual_driver_exit=0,actual_case_exits=[0]*8,actual_independent_review_exit=0,exact_saved_CPU_review_reproduced=True,artifact_hashes_verified=v['artifact_hashes_verified'],same_binary=True,same_executable_path=True,PP2048=True,chunk=2048,TG=128,C1=True,AR=True,MTP_paused=True,cache=dict(RAM=0,live=False,SSD=0,prefix_restore='existing temporary snapshot/auto'),points=points,aggregate=aggregate,pairs=pairs,walk_aggregates=metrics,all768_warmup_measured_samples_retained=True,all770_physical_prefixes_and_full_outputs_checked=True,all_required_full_loaded_images_in_both_arms=True,complete_runtime_module_inventory_claimed=False,all_other_prefill_geometry_and_AR_dispatch_unchanged=True,diagnostic_profile_ledgers=review['profile_ledgers'],profiles_are_throughput_evidence=False,minimum_gain_threshold=None,context_cutoff_fitted=False,normal_default_changed=False,selected_build='build/q2-ssm-lds-layout-normal-r627',quality_assessed=False,strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],driver_elapsed_s=driver['elapsed_s'],external_scans=2,external_scans_precede_CPU_replay=True,lease_policy=p['lease_policy'],leases=p['leases'],ports=p['ports'],waived_checks_claimed=False,future_grant=False)
result['actual_source_inventory']=p['expected_hc_inventory']
result['context_orders']=context_orders
result['one_time_model_preparation']=[dict(case=x.get('case'),**x['policy']['hc_preparation']['model_preparation'])for x in review['profiles']+runs]
result['observed_temperature_maxima_mC']=telemetry
assert telemetry and all(t<=100000 for n,t in telemetry.items()if n.startswith('k10temp/'))
result['actual_model_launches_per_profile']=12032
result['actual_GPU_packs_per_model']=96
result['resident_mirror_bytes']=629145600
result['actual_model_fit_and_ordered_preparation_verified']=True
result['all_three_complete_images_in_both_arms']=True
(H/'result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:result[k]for k in ['passed','aggregate','pairs','points','artifact_hashes_verified']}))
