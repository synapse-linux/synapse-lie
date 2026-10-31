# SPDX-License-Identifier: MIT
"""Independently recover actual pointer residues and verify frozen provenance."""
import csv,hashlib,json,subprocess
from pathlib import Path
from elftools.elf.elffile import ELFFile
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];x=read(H/'result.json');v=read(H/'verification.json')
s=read(root/'strong-closure.json');review=read(root/'independent-review.json');external=read(H/'external-check.json')
assert sha(H/'window-plan.json')==sha(root/'plan.json')==(H/'window-plan.sha256').read_text().strip()==x['plan_sha256']
assert x==read(R/'docs/development/validation/qwen-output-model-loans-r690-2026-10-31.json')
assert x['passed']and x['decision']=='ACTUAL_MODEL_PAYLOADS_MATCH_ALIGNED_COMPONENT'
assert x['actual_original_model_requests']==2 and x['metadata_events']==72
assert not any(x[key]for key in['performance_assessed','new_model_PP_TG','quality_assessed','hardware_transaction_cause_proven','normal_default_changed','owned_GPU_work_remaining','future_grant'])
assert x['actual_allocation_base_or_tensor_names_queried']is False and x['GPU_values_read']is False
rows=list(csv.DictReader((H/'loans.csv').open()));assert len(rows)==72
for index,run in enumerate(review['runs']):
 prefix='LIE_QWEN_OUTPUT_LOAN '
 actual=[json.loads(line[len(prefix):])for line in(root/(str(index)+'-'+p['cases'][index]+'.log')).read_text().splitlines()if line.startswith(prefix)]
 assert len(actual)==36 and actual==run['loan_metadata']['records']
 assert [row['sequence']for row in actual]==list(range(1,37))
 for j,row in enumerate(actual):
  assert [row[key]%256 for key in['weights','input','output']]==[0,0,0]==row['payload_mod256']
  for key in['weights','input','output','stream','sequence','rows','m','k','weights_bytes','input_bytes','output_bytes']:
   assert int(rows[index*36+j][key])==row[key],key
 assert len({row['weights']for row in actual})==36
 assert all(len({row[key]for row in actual})==1 for key in['input','output','stream'])
 assert run['performance_assessed']is False and run['quality_assessed']is False
 assert run['physical_prefix_and_native_first_output_checked']and run['actual_complete_loaded_images_verified']
 command=read(root/(str(index)+'-'+p['cases'][index]+'-command.json'))
 assert command['env_delta']['LIE_DIAG_OUTPUT_COMPLETE_TILE']==str(index)
 assert command['diagnostic']and command['performance_assessed']is False
assert sha(H/'loans.csv')==sha(D/'OUTPUT-MODEL-LOANS-R690.csv')
assert sha(root/'strong-closure.json')==x['strong_sha256']==v['strong_sha256']
assert sha(root/'release.json')==x['release_sha256']==v['release_sha256']==external['release_sha256']
assert s['passed']and s['independent_review_exit_code']==0 and len(s['artifact_hashes'])==48
assert s['commands']==[dict(case=case,index=i,actual_exit_code=0)for i,case in enumerate(p['cases'])]
for name,digest in s['artifact_hashes'].items():assert sha(root/name)==digest,name
replay=read(H/'independent-exact-CPU-replay.json')
assert replay['passed']and replay['identical_to_frozen_review']and replay['artifact_hashes_reverified_after_replay']and replay['GPU_used']is False
assert replay['artifact_hashes_verified']==s['artifact_hashes']
assert read(H/'independent-exact-CPU-replay-exit.json')['actual_exit_code']==0
assert external['passed']and len(external['scans'])==2
assert all(not r['kfd']and not r['owned_pids']and not any(r['groups'].values())for r in external['scans'])
for mapping in['source_sha256','analysis_source_sha256']:
 for path,digest in p[mapping].items():assert sha(R/path)==digest,path
for name,path in p['local_inputs'].items():assert sha(R/path)==p['staged_sha256'][name],name
b=read(H/'build-result.json')
for path,digest in b['original_link_inputs_sha256'].items():assert sha(Path(path))==digest,path
for entries in[b['normal_binaries'],b['matched_parent_binaries']]:
 for pin in entries.values():assert sha(R/pin['path'])==pin['sha256']
def fatbin(path):
 with Path(path).open('rb')as f:return ELFFile(f).get_section_by_name('.hip_fatbin').data()
assert fatbin(R/b['binary']['path'])==fatbin(R/b['matched_parent_binaries']['captured']['path'])
assert len(fatbin(R/b['binary']['path']))==b['hip_fatbin']['bytes']
assert hashlib.sha256(fatbin(R/b['binary']['path'])).hexdigest()==b['hip_fatbin']['sha256']==p['hip_fatbin_sha256']
assert read(H/'review-method-checks.json')['actual_successful_child_flows_checked']
assert len(read(H/'method-checks.json')['negative_controls'])==90
assert len(read(H/'review-method-checks.json')['negative_controls'])==19
assert len(read(H/'freeze-checks.json')['invalid_fresh_states_rejected'])==20
for folder in['method-corrected-thermal','review-method-corrected-thermal','freeze-control-thermal','freeze-thermal','analysis-thermal','publication-thermal']:
 assert read(H/folder/'result.json')['exit_code']==0,folder
current=read(E/'CURRENT.json')
before=json.loads(subprocess.check_output(['git','show','HEAD:evidence/q2-ar-prefill-recovery-20261019/CURRENT.json'],cwd=R))
for key in['selected_build','selected_normal_build','selected_artifacts','latest_canonical_C1_AR_points','latest_canonical_C1_AR_points_scope','latest_model_qualification']:
 assert current[key]==before[key],key
assert current['latest_release']['release_sha256']==x['release_sha256']
assert current['next']==current['next_action']==x['next']
prov=read(R/'third_party/gufo/qwen-output-fixed.json');assert prov['actual_model_pointer_alignment_observed']is True
assert prov['observed_origin_scope']['events']==72
out=dict(passed=True,actual72_raw_pointer_records_independently_recovered=True,
 both_model_arms_match_aligned_fixture=True,artifact_hashes_reverified=48,
 exact_frozen_CPU_replay_verified=True,all38_GPU_bytes_and_original_archives_verified=True,
 frozen_source_and_input_hashes_unchanged=True,normal_selection_and_all_canonical_model_rates_unchanged=True,
 early_CPU_failures_and_successful_child_tests_retained=True,
 new_performance_or_quality_claimed=False,hardware_cause_claimed=False,new_GPU_work=False,goal_complete=False)
(H/'publication-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
