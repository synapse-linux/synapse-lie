# SPDX-License-Identifier: MIT
"""Independent publication verification from frozen event totals and receipts."""
import csv,hashlib,json,math,subprocess
from fractions import Fraction
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(a,b):assert math.isclose(float(a),b,rel_tol=1e-12,abs_tol=1e-10),(a,b)
p=read(H/'window-plan.json');root=H/p['label'];x=read(H/'result.json');v=read(H/'verification.json')
s=read(root/'strong-closure.json');review=read(root/'independent-review.json');external=read(H/'external-check.json')
assert sha(H/'window-plan.json')==(H/'window-plan.sha256').read_text().strip()==sha(root/'plan.json')==x['plan_sha256']
assert x==read(R/'docs/development/validation/qwen-output-origin-r688-2026-10-31.json')
assert x['decision']=='COMPONENT_ALLOCATION_ORIGIN_REVERSES_VARIANT_RANKING'
assert x['actual_GPU_test']and not x['model_PP_TG_measured']and not x['normal_default_changed']
assert not x['actual_model_pointer_alignment_observed']and not x['hardware_cause_proven']
assert review['all_four_full_output_sequences_identical']and review['encoded_sources_and_oracle_witnesses_identical']
pooled={'guarded':[],'aligned':[]}
for comparison,published in zip(review['comparisons'],x['comparisons'],strict=True):
 assert comparison['case']==published['case'];t=comparison['component']['timing']
 origin=published['origin'];rows=t['pairs'][2:];assert len(rows)==12
 pooled[origin]+=rows
 for group,expected in[(rows,published),*[( [r for r in rows if r['first']==first],published['orders'][order])for first,order in[(0,'AB'),(1,'BA')]]]:
  durations={arm:sum(Fraction(str(row[arm+'_ms']))for row in group)/(len(group)*48)for arm in['native','candidate']}
  check(durations['native'],expected['native_ms']);check(durations['candidate'],expected['candidate_ms'])
  delta=100*(durations['candidate']/durations['native']-1);check(delta,expected['latency_delta_percent'])
  assert (delta<0)if origin=='guarded'else(delta>0)
for origin,rows in pooled.items():
 assert len(rows)==24
 durations={arm:sum(Fraction(str(row[arm+'_ms']))for row in rows)/(24*48)for arm in['native','candidate']}
 for arm in['native','candidate']:check(durations[arm],x['by_origin'][origin][arm+'_ms'])
 check(100*(durations['candidate']/durations['native']-1),x['by_origin'][origin]['latency_delta_percent'])
assert len(s['artifact_hashes'])==v['artifact_hashes_verified']==x['artifact_hashes_verified']==93
assert v['local_artifact_hashes_verified']==89 and v['full_array_CPU_replay']and v['external_passed']
assert sha(root/'strong-closure.json')==x['strong_sha256']==v['strong_sha256']
assert sha(root/'release.json')==x['release_sha256']==v['release_sha256']==external['release_sha256']
assert s['passed']and s['independent_review_exit_code']==0
replay=read(H/'remote-full-array-replay.json')
assert read(H/'remote-full-array-replay-exit.json')['actual_exit_code']==0
assert replay['passed']and replay['identical_to_frozen_review']and replay['GPU_used']is False
assert replay['artifact_hashes_verified']==s['artifact_hashes']
raw={case+'/arrays.bin.gz'for case in p['cases']}
for name,digest in s['artifact_hashes'].items():
 if name not in raw:assert sha(root/name)==digest,name
 else:
  a=replay['raw_arrays'][name.split('/')[0]];assert a['sha256']==digest and a['bytes']>0
for mapping in['source_sha256','analysis_source_sha256']:
 for name,digest in p[mapping].items():assert sha(R/name)==digest,name
for name,path in p['local_inputs'].items():assert sha(R/path)==p['staged_sha256'][name],name
assert external['passed']and len(external['scans'])==2
assert all(not row['kfd']and not row['owned_pids']and not any(row['groups'].values())for row in external['scans'])
for field,want in[('complete_array_pairs',336),('private_shape_array_pairs',216),('native_fallback_array_pairs',120),('FP64_witnesses',5376),('actual_graphs',12),('actual_graph_arguments',240)]:assert review[field]==want
for source,suffix,count in[('samples.csv','SAMPLES',56),('orders.csv','ORDERS',8)]:
 assert len(list(csv.DictReader((H/source).open())))==count
 assert sha(H/source)==sha(D/('OUTPUT-ALLOCATION-ORIGIN-R688-'+suffix+'.csv'))
build=read(E/'r686-output-origin-preparation/build-result.json')
assert build['passed']and build['CPU_CTests']==3 and build['numerical_object_rebuilt']is False
for entry in[build['binary'],build['exact_numerical_object'],build['original_fixture']['binary']]:assert sha(R/entry['path'])==entry['sha256']
for path,digest in build['source_sha256'].items():assert sha(R/path)==digest,path
for folder in['build-thermal']:
 assert read(E/'r686-output-origin-preparation'/folder/'result.json')['exit_code']==0
assert read(H/'preflight-flow-checks.json')['real_R687_missing_third_fixture_rejected']
assert read(E/'r687-output-origin-component/failure-verification.json')['GPU_commands']==0
failed=E/'r687-output-origin-component';fp=read(failed/'window-plan.json')
for name,digest in fp['analysis_source_sha256'].items():assert sha(R/name)==digest,name
for folder in['method-thermal','preflight-flow-thermal','freeze-control-thermal','freeze-thermal','analysis-thermal','publication-thermal']:
 assert read(H/folder/'result.json')['exit_code']==0,folder
current=read(E/'CURRENT.json')
before=json.loads(subprocess.check_output(['git','show','HEAD:evidence/q2-ar-prefill-recovery-20261019/CURRENT.json'],cwd=R))
for key in['selected_build','selected_normal_build','selected_artifacts','latest_canonical_C1_AR_points','latest_canonical_C1_AR_points_scope','latest_model_qualification']:
 assert current[key]==before[key],key
for entry in current['selected_normal_build']['binaries'].values():assert sha(R/entry['path'])==entry['sha256']
assert current['latest_release']['release_sha256']==x['release_sha256']and not current['owned_gpu_work_remaining']
assert current['next_action']==current['next']==x['next']
out=dict(passed=True,raw_event_totals_independently_rederived=True,all56_pairs_and8_strata_preserved=True,
 all_replicate_and_order_signs_confirm_origin_rank_reversal=True,artifact_hashes_verified=93,
 full_saved_CPU_replay_verified=True,all_four_encoded_source_and_output_sequences_identical=True,
 actual_graph_origins_verified=True,frozen_R687_R688_sources_and_inputs_unchanged=True,
 R687_unadmitted_failure_and_actual_preflight_regression_test_retained=True,
 all_normal_binaries_and_canonical_model_rates_unchanged=True,next_step_aliases_consistent=True,actual_model_pointer_origin_observed=False,
 no_new_GPU_work=True,goal_complete=False)
(H/'publication-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
