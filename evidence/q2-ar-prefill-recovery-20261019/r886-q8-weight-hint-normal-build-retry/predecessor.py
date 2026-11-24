# SPDX-License-Identifier: MIT
"""Bind failed-but-retired R874, preserving its failed build verdict."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;OLD=H.parent/'r874-q8-weight-hint-normal-build'
WANT='d1f2c90be16abed3d5baa44796921adc0e51eb5451502eeff2e4f8b961e4edca'
STRONG='c7057fb48653efa029608f93d625252a962d661b0c27e87eec5450db5c3fd104'
RELEASE='8676f19e05de49943ee72eec43895487ed3a7343549cbff08e3976e444899e58'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())

def bind_collected():
 p=read(OLD/'masked-build-plan.json');assert sha(OLD/'masked-build-plan.json')==WANT
 root=OLD/p['label'];s=read(root/'strong-closure.json');r=read(root/'release.json')
 a=read(root/'admission.json');e=read(OLD/'external-check.json');v=read(OLD/'verification.json')
 assert sha(root/'plan.json')==WANT
 assert sha(root/'strong-closure.json')==STRONG and sha(root/'release.json')==RELEASE
 assert s['plan_sha256']==r['plan_sha256']==a['plan_sha256']==WANT
 assert s['passed']is r['passed']is v['passed']is False
 assert r['strong_closure_sha256']==STRONG and r['future_grant']is s['future_grant']is False
 assert v['strong_sha256']==STRONG and v['release_sha256']==e['release_sha256']==RELEASE
 assert v['full_build_outputs_collected']is v['external_passed']is e['passed']is True
 assert type(read(OLD/'external-check-exit.json')['actual_exit_code'])is int
 assert read(OLD/'external-check-exit.json')['actual_exit_code']==0
 assert p['lease_policy']==r['lease_policy']==a['lease_policy']=='owner-waived-five-fds'
 assert p['leases']==[] and p['ports']==[]
 assert e['boot_matches']is e['receipts_match']is e['model_metadata_unchanged']is True
 identities=s['owned_identities'];assert identities
 groups={str(row['process_group'])for row in identities}
 for scans in (s['scans'],e['scans']):
  assert len(scans)==2
  for scan in scans:
   assert scan['kfd']==[] and set(scan['groups'])==groups
   assert all(x==[]for x in scan['groups'].values())and scan.get('owned_pids',[])==[]
 for identity in [a,*identities]:
  fields=('supervisor_pid','supervisor_start_ticks')if identity is a else ('pid','start_ticks','process_group')
  assert all(type(identity[k])is int and identity[k]>0 for k in fields)
 remote='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+p['label']
 tail=e['registry_tail'];assert tail['label']==p['label']and tail['event']=='window_release'
 assert tail['boot_id']==p['boot_id']and tail['future_grant']is False
 assert tail['receipt']==remote+'/release.json'and tail['receipt_sha256']==RELEASE and tail['strong_closure_sha256']==STRONG
 assert type(v['artifact_hashes_verified'])is int and v['artifact_hashes_verified']==len(s['artifact_hashes'])==7373
 for name,pin in s['artifact_hashes'].items():
  f=root/name;assert f.is_file()and not f.is_symlink()and f.resolve().is_relative_to(root.resolve())
  assert sha(f)==pin,name
 return dict(label=p['label'],plan_sha256=WANT,strong_sha256=STRONG,release_sha256=RELEASE,
  remote_root=remote,boot_id=p['boot_id'],registry_tail=tail,
  supervisor_pid=a['supervisor_pid'],supervisor_start_ticks=a['supervisor_start_ticks'],owned_identities=identities,
  original_operational_passed=False,original_failure_preserved=True,artifact_hashes_reverified=7373,
  local_terminal_receipt_sha256={n:sha(root/n)for n in ['plan.json','admission.json','strong-closure.json','release.json']},
  local_external_verification_sha256=sha(OLD/'external-check.json'),future_grant=False)
