# SPDX-License-Identifier: MIT
"""Freeze HC-up only after the complete model predecessor and fresh live gates."""
import hashlib,importlib.util,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];Q=H.parent/'r720-attention-tagged-normal-model256k'
read=lambda path:json.loads(path.read_bytes())
def sha(path):
 with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()

def closed_predecessor(base,expected_label):
 plan=read(base/'window-plan.json');assert plan['label']==expected_label
 assert sha(base/'window-plan.json')==(base/'window-plan.sha256').read_text().strip()
 # This guard is before any SSH or stage. A model process or pending keeper
 # cannot become a new component admission merely because its KFD is idle.
 driver=read(base/'actual-window-driver-result.json');assert driver['actual_child_exit_code']==0 and not driver['timeout']and driver['error']is None
 verified=read(base/'verification.json');external=read(base/'external-check.json');replay=read(base/'independent-exact-CPU-replay.json')
 assert verified['passed']and verified['external_passed']and verified['actual_launch_exit']==0 and external['passed']
 assert replay['passed']and replay['saved_review_exactly_reproduced']and replay['saved_artifact_hashes_reverified_after_replay']
 root=base/plan['label'];strong=read(root/'strong-closure.json');release=read(root/'release.json')
 assert strong['passed']and release['passed']and strong['independent_review_exit_code']==0 and not strong.get('error')
 assert strong['commands']==[dict(case=case,index=index,actual_exit_code=0)for index,case in enumerate(plan['cases'])]
 assert len(plan['cases'])==8 and release['future_grant']is False and release['lease_policy']=='owner-waived-five-fds'
 assert sha(root/'strong-closure.json')==verified['strong_sha256']==release['strong_closure_sha256']
 assert sha(root/'release.json')==verified['release_sha256']==external['release_sha256']
 assert len(external['scans'])==2 and all(not x['owned_pids']and not x['kfd']and not any(x['groups'].values())for x in external['scans'])
 assert len(strong['artifact_hashes'])==verified['artifact_hashes_verified']
 for name,want in strong['artifact_hashes'].items():
  file=R/plan['local_inputs'][name]if name in ('qwen-bench','qwen-control','qwen-candidate')else root/name
  assert sha(file)==want,name
 return plan,verified

def accept_live(p,prior,verified,live):
 assert live['boot_id']==p['boot_id']and live['KFD']==[]
 tail=live['tail'];assert tail['event']=='window_release'and tail['label']==prior['label']and tail['boot_id']==p['boot_id']
 assert tail['future_grant']is False
 assert live['strong_sha256']==verified['strong_sha256']==tail['strong_closure_sha256']
 assert live['release_sha256']==verified['release_sha256']==tail['receipt_sha256']
 assert tail['receipt']=='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+prior['label']+'/release.json'
 assert live['model_stat']==p['model_assets']['qwen']['stat']
 assert type(live['memory_available_kib'])is int and live['memory_available_kib']>=p['min_memory_available_kib']
 assert type(live['disk_free_bytes'])is int and live['disk_free_bytes']>=p['min_disk_free_bytes']
 assert live['CPU_mC']and all(type(t)is int and -20000<t<=p['cpu_limit_mc']for t in live['CPU_mC'])
 assert live['installed_files']==p['installed_files']
 digest=live['registry_sha256'];assert type(digest)is str and len(digest)==64 and all(c in '0123456789abcdef'for c in digest)

def local_ready():
 p=read(H/'method-draft.json');c=read(H/'method-checks.json');assert c['passed']and c['CPU_only']and not c['GPU_used']
 assert c['plan_sha256']==sha(H/'method-draft.json')and len(c['negative_controls'])==68 and len(c['unchanged_owned_helpers'])==18
 assert c['actual_nonzero_child_exit7_preserved']and c['actual_owned_child_timeout124_preserved']and c['complete_staged_reviewer_CLI_checked']
 assert c['new_local_HIP_fixture_preflight_executed']is False and c['masked_fixture_preflight_required_in_future_window']
 assert read(H/'method-thermal/result.json')['exit_code']==0
 for name,want in c['source_sha256'].items():assert sha(H/name)==want,name
 for name,path in p['local_inputs'].items():assert sha(R/path)==p['staged_sha256'][name]and(R/path).stat().st_size==p['staged_sizes'][name],name
 for name,want in p['source_sha256'].items():assert sha(R/name)==want,name
 for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:assert p[key]==sha(H/name),key
 return p

def main():
 assert not(H/'window-plan.json').exists()
 p=local_ready();prior,verified=closed_predecessor(Q,p['predecessor_pending'])
 fresh=read(H/'fresh-state-checks.json');assert fresh['passed']and len(fresh['refused_mutations'])>=22
 for name,want in fresh['source_sha256'].items():assert sha(H/name)==want,name
 source=(H/'window-runner.py').read_text().split("if __name__ == '__main__':")[0]
 code=source+'\nimport shutil\nsignal.alarm(30)\np='+repr(p)+'''
raw=Path(p['registry_path']).read_bytes();tail=json.loads(raw.splitlines()[-1]);receipt=Path(tail['receipt'])
p['previous_registry_sha256']=digest(raw);p['previous_registry_event']=tail
precheck(p)
installed=[]
for row in p['installed_files']:
 thermal(p['cpu_limit_mc']);path=Path(row['path']);assert path.is_file() and path.stat().st_size==row['bytes']
 installed.append(dict(path=row['path'],bytes=path.stat().st_size,sha256=sha_file(path)))
assert installed==p['installed_files']and raw==Path(p['registry_path']).read_bytes()and not kfd()
cpu=[int(t.read_text())for d in Path('/sys/class/hwmon').glob('hwmon*')if(d/'name').exists()and(d/'name').read_text().strip()=='k10temp'for t in d.glob('temp*_input')]
print(json.dumps(dict(boot_id=p['boot_id'],tail=tail,registry_sha256=digest(raw),strong_sha256=sha_file(receipt.parent/'strong-closure.json'),release_sha256=sha_file(receipt),model_stat=stat(p['model_path']),KFD=kfd(),memory_available_kib=next(int(x.split()[1])for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')),disk_free_bytes=shutil.disk_usage(receipt.parent).free,CPU_mC=cpu,installed_files=installed)))
'''
 result=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -'],input=code.encode(),capture_output=True,timeout=45)
 (H/'freeze-lookup.json').write_text(json.dumps(dict(actual_exit_code=result.returncode,stdout=result.stdout.decode(errors='replace'),stderr=result.stderr.decode(errors='replace')),indent=2)+'\n')
 assert result.returncode==0,result.stderr.decode(errors='replace')
 live=json.loads(result.stdout);accept_live(p,prior,verified,live)
 p.pop('predecessor_pending');p.update(method_only_draft=False,previous_registry_event=live['tail'],previous_registry_sha256=live['registry_sha256'],
 predecessor=dict(label=prior['label'],plan_sha256=sha(Q/'window-plan.json'),strong_sha256=verified['strong_sha256'],release_sha256=verified['release_sha256'],workload_passed=True,independent_retirement_verified=True),
 method_checks_sha256=sha(H/'method-checks.json'),fresh_state_checks_sha256=sha(H/'fresh-state-checks.json'),source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
 analysis_source_sha256={str(q.relative_to(R)):sha(q)for q in H.glob('*.py')})
 spec=importlib.util.spec_from_file_location('prepared_hcu_keeper',H/'window-runner.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);module.validate_scope(p,H/'not-created')
 with(H/'window-plan.json').open('x')as output:json.dump(p,output,sort_keys=True,indent=2);output.write('\n')
 (H/'window-plan.sha256').write_text(sha(H/'window-plan.json')+'\n');(H/'freeze-live.json').write_text(json.dumps(live,indent=2)+'\n')
 print(json.dumps(dict(passed=True,GPU_started=False,plan_sha256=sha(H/'window-plan.json'),predecessor_verified=prior['label'])))

if __name__=='__main__':main()
