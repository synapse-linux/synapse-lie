# SPDX-License-Identifier: MIT
"""Retirement of the exact canonical campaign, independent of build artifacts."""
import hashlib,json
from pathlib import Path
LABEL='lie-q8-normal-delivery-model256k-20261108-r888'
PLAN_SHA='a42aba427ccbe9b49298f089b327e565c321780a47f8493a61a49593c5638f4d'
CASES=['control-warmup','candidate-warmup','control-a','candidate-a','candidate-b','control-b']
class NotReady(RuntimeError):pass

def sha(path):
 with Path(path).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def read(path):return json.loads(Path(path).read_bytes())

def validate(plan,plan_sha,strong,strong_sha,release,release_sha,admission,external,verified,driver,review):
 assert plan['label']==LABEL and plan['schema']=='synapse-lie.q8-normal-delivery-model256k.v1'
 assert plan['model_inference']is True and plan['profiler_used']is False and plan['normal_default_changed']is False
 assert plan['lease_policy']=='owner-waived-five-fds'and plan['leases']==[]and plan['ports']==[]and plan['future_grant']is False
 assert verified['passed']is verified['external_passed']is verified['complete_model_profiles_collected']is True
 assert verified['strong_sha256']==strong_sha==release['strong_closure_sha256']
 assert verified['release_sha256']==release_sha==external['release_sha256']
 assert strong['plan_sha256']==release['plan_sha256']==admission['plan_sha256']==review['plan_sha256']==plan_sha
 assert strong['label']==LABEL and strong['passed']is release['passed']is review['passed']is True
 assert strong['future_grant']is release['future_grant']is False
 assert release['lease_policy']==admission['lease_policy']==plan['lease_policy']
 assert type(driver['actual_child_exit_code'])is int and driver['actual_child_exit_code']==0 and driver['timeout']is False and driver['error']is None
 assert type(strong['independent_review_exit_code'])is int and strong['independent_review_exit_code']==0
 assert [c['case']for c in strong['commands']]==CASES
 assert all(type(c['actual_exit_code'])is int and c['actual_exit_code']==0 for c in strong['commands'])
 for key,n in [('actual_original_model_frontiers',768),('measured_frontiers',512),('warmup_frontiers',256),('excluded_samples',0)]:assert type(review[key])is int and review[key]==n,key
 assert review['ABBA']is review['all_samples_retained']is review['all_physical_inputs_and_checkpoint_scopes_verified']is True
 assert review['same_binary']is False and review['same_frontend_objects']is True and review['performance_assessed']is True
 assert review['quality_assessed']is review['normal_default_changed']is review['future_grant']is False
 assert type(verified['artifact_hashes_verified'])is int and verified['artifact_hashes_verified']==len(strong['artifact_hashes'])>0
 for k in ['supervisor_pid','supervisor_start_ticks']:assert type(admission[k])is int and admission[k]>0
 identities=strong['owned_identities'];assert identities
 for row in identities:assert all(type(row[k])is int and row[k]>0 for k in ['pid','start_ticks','process_group'])
 groups={str(row['process_group'])for row in identities}
 for scans in (strong['scans'],external['scans']):
  assert len(scans)==2
  for scan in scans:assert scan['kfd']==[]and set(scan['groups'])==groups and all(v==[]for v in scan['groups'].values())and scan.get('owned_pids',[])==[]
 assert external['passed']is external['boot_matches']is external['receipts_match']is external['model_metadata_unchanged']is True
 assert external['ports_free']=={}
 tail=external['registry_tail'];remote=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/LABEL
 assert tail['label']==LABEL and tail['event']=='window_release'and tail['boot_id']==plan['boot_id']and tail['owner']=='synapse-lie-root'
 assert tail['future_grant']is False and tail['receipt']==str(remote/'release.json')and tail['receipt_sha256']==release_sha and tail['strong_closure_sha256']==strong_sha
 return dict(label=LABEL,plan_sha256=plan_sha,strong_sha256=strong_sha,release_sha256=release_sha,boot_id=plan['boot_id'],
  model_assets=plan['model_assets'],remote_root=str(remote),registry_tail=tail,supervisor_pid=admission['supervisor_pid'],
  supervisor_start_ticks=admission['supervisor_start_ticks'],owned_identities=identities,original_operational_passed=True,
  original_performance_verdict_not_promoted=True,live_process_absence_verified_by_this_CPU_function=False,future_grant=False)

def bind_collected(directory):
 directory=Path(directory)
 if not(directory/'verification.json').is_file():raise NotReady('Original R888 canonical campaign has not completed verified collection')
 root=directory/LABEL;terminal=['plan.json','strong-closure.json','release.json','admission.json','independent-review.json']
 if not all((directory/n).is_file()for n in ['window-plan.json','window-plan.sha256','external-check.json','external-check-exit.json','actual-window-driver-result.json'])or not all((root/n).is_file()for n in terminal):raise NotReady('Original R888 terminal receipt set is incomplete')
 assert sha(directory/'window-plan.json')==sha(root/'plan.json')==PLAN_SHA==(directory/'window-plan.sha256').read_text().strip()
 ex=read(directory/'external-check-exit.json')['actual_exit_code'];assert type(ex)is int and ex==0
 s=read(root/'strong-closure.json');actual={str(f.relative_to(root))for f in root.rglob('*')if f.is_file()}
 assert actual==set(s['artifact_hashes'])|{'strong-closure.json','release.json'}
 for name,pin in s['artifact_hashes'].items():
  relative=Path(name);f=root/relative
  assert not relative.is_absolute()and '..'not in relative.parts and not f.is_symlink()and f.resolve().is_relative_to(root.resolve())
  assert relative.suffix not in ('.gguf','.safetensors')and f.stat().st_size<=512*1024**2
  assert sha(f)==pin,name
 out=validate(read(root/'plan.json'),PLAN_SHA,s,sha(root/'strong-closure.json'),read(root/'release.json'),sha(root/'release.json'),read(root/'admission.json'),
  read(directory/'external-check.json'),read(directory/'verification.json'),read(directory/'actual-window-driver-result.json'),read(root/'independent-review.json'))
 out['local_terminal_receipt_sha256']={n:sha(root/n)for n in terminal};out['collection_verification_sha256']=sha(directory/'verification.json');return out
