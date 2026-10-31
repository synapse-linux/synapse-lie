# SPDX-License-Identifier: MIT
"""Freeze after verified R646 original-model closure and fresh read-only .157 observations."""
import hashlib,importlib.util,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];P=H.parent/'r646-hc-up-panel-model8k'
read=lambda p:json.loads(Path(p).read_text())
def sha(p):
 with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def local_ready():
 p=read(H/'method-draft.json');c=read(H/'method-checks.json')
 assert c['passed']and c['CPU_only']and not c['GPU_used']and c['plan_sha256']==sha(H/'method-draft.json')
 assert len(c['negative_controls'])>=55 and len(c['stage_negative_controls'])==6
 assert len(c['trace_negative_controls'])==9 and len(c['preparation_negative_controls'])==7
 assert c['owned_helpers_and_main_flow_preserved']and c['stage_extraction_body_unchanged_except_inventory']
 assert c['retained_actual_256K_walk_reader_passed']and c['synthetic_trace_fixture_not_GPU_qualification']
 assert read(H/'method-tests-thermal/result.json')['exit_code']==0
 for name,want in c['source_sha256'].items():assert sha(H/name)==want,name
 for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:assert p[key]==sha(H/name)
 for name,path in p['local_inputs'].items():assert sha(R/path)==p['staged_sha256'][name]and(R/path).stat().st_size==p['staged_sizes'][name],name
 for path,want in p['source_sha256'].items():assert sha(R/path)==want,path
 assert p['predecessor_pending_plan_sha256']==sha(P/'window-plan.json')
 return p

def closed_predecessor(plan):
 prior=read(P/'window-plan.json');v=read(P/'verification.json');root=P/prior['label']
 strong=read(root/'strong-closure.json');release=read(root/'release.json');external=read(P/'external-check.json')
 driver=read(P/'actual-window-driver-result.json');replay=read(P/'independent-exact-CPU-replay.json')
 assert driver['actual_child_exit_code']==v['actual_launch_exit']==0 and not driver['timeout']and driver['error']is None
 assert v['passed']and v['external_passed']and external['passed']and strong['passed']and release['passed']
 assert strong['independent_review_exit_code']==0
 assert strong['plan_sha256']==release['plan_sha256']==sha(P/'window-plan.json')
 assert strong['commands']==[dict(case=c,index=i,actual_exit_code=0)for i,c in enumerate(prior['cases'])]
 assert not strong.get('retirement_errors')and not strong.get('closure_error')and not strong.get('model_error')
 assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
 assert sha(root/'release.json')==v['release_sha256']==external['release_sha256']
 assert len(external['scans'])==2 and all(not s['kfd']and not s['owned_pids']and not any(s['groups'].values())for s in external['scans'])
 assert sha(P/'external-check.py')==v['external_checker_sha256']==prior['external_checker_sha256']
 assert release['future_grant']is False and release['lease_policy']=='owner-waived-five-fds'
 assert replay['passed']and replay['actual_CPU_replay']and replay['saved_review_exactly_reproduced']and replay['saved_artifact_hashes_reverified_after_replay']
 assert replay['frozen_reviewer_changed']is False
 assert len(strong['artifact_hashes'])==v['artifact_hashes_verified']==replay['artifact_hashes_verified']==174
 assert sha(P/'window-plan.json')==replay['plan_sha256']and replay['strong_sha256']==v['strong_sha256']
 for name,want in strong['artifact_hashes'].items():assert sha(R/prior['local_inputs'][name]if name=='qwen-bench'else root/name)==want,name
 assert plan['predecessor_pending']==prior['label']
 return prior,v

def accept_live(p,prior,v,live):
 assert live['boot_id']==p['boot_id']and not live['kfd']
 tail=live['tail'];assert tail['boot_id']==p['boot_id']and tail['event']=='window_release'and tail['label']==prior['label']
 assert live['strong_sha256']==v['strong_sha256']==tail['strong_closure_sha256']
 assert live['release_sha256']==v['release_sha256']==tail['receipt_sha256']
 assert tail['receipt']=='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+prior['label']+'/release.json'
 assert tail['future_grant']is False and live['model_stat']==p['model_assets']['qwen']['stat']
 assert live['memory_available_kib']>=p['min_memory_available_kib']and live['disk_free_bytes']>=p['min_disk_free_bytes']
 assert live['CPU_mC']and all(-20000<x<=p['cpu_limit_mc']for x in live['CPU_mC'])
 assert live['profiler_sha256']==p['profiler_sha256']
 assert live['installed_files']=={x['path']:x['sha256']for x in p['installed_files']}
 assert live['storage']==p['expected_source_storage']and live['hc_inventory']==p['expected_hc_inventory']

def main():
 assert not (H/'window-plan.json').exists()
 tests=read(H/'freeze-checks.json');assert tests['passed']and tests['CPU_only']and not tests['GPU_used']
 assert len(tests['negative_controls'])>=19 and tests['actual_R646_174_artifacts_and_exact_replay_reverified']
 for name,want in tests['source_sha256'].items():assert sha(H/name)==want,name
 assert read(H/'freeze-tests-thermal-attempt2/result.json')['exit_code']==0
 p=local_ready();prior,v=closed_predecessor(p)
 source=(H/'window-runner.py').read_text().split("if __name__ == '__main__':")[0]
 inventory=(H/'hc-inventory.py').read_text().split("if __name__=='__main__':")[0]
 code=source+'\nsignal.alarm(30)\np='+repr(p)+'\n'
 code+="ns={'__name__':'frozen_HC_metadata'};exec("+repr(inventory)+",ns)\n"
 code+="""raw=Path(p['registry_path']).read_bytes();tail=json.loads(raw.splitlines()[-1]);receipt=Path(tail['receipt'])
 p['previous_registry_sha256']=digest(raw);p['previous_registry_event']=tail
 precheck(p)
 cpu=[int(t.read_text())for d in Path('/sys/class/hwmon').glob('hwmon*')if(d/'name').exists()and(d/'name').read_text().strip()=='k10temp'for t in d.glob('temp*_input')]
 print(json.dumps(dict(boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),registry_sha256=digest(raw),tail=tail,
 strong_sha256=sha_file(receipt.parent/'strong-closure.json'),release_sha256=sha_file(receipt),kfd=kfd(),model_stat=stat(p['model_path']),
 memory_available_kib=next(int(x.split()[1])for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')),
 disk_free_bytes=shutil.disk_usage(receipt.parent).free,CPU_mC=cpu,profiler_sha256=sha_file(p['profiler_path']),
 installed_files={x['path']:sha_file(x['path'])for x in p['installed_files']},storage=inspect(p),
 hc_inventory=ns['inspect'](p['model_path'],p['model_assets']['qwen']['stat']))))
 """
 # The extra indentation above belongs only to this source literal.
 code=code.replace('\n p[','\np[').replace('\n precheck','\nprecheck').replace('\n cpu=','\ncpu=').replace('\n print(','\nprint(')
 result=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -'],input=code,text=True,capture_output=True,timeout=45)
 (H/'freeze-lookup.json').write_text(json.dumps(dict(actual_exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr),indent=2)+'\n')
 assert result.returncode==0,result.stderr
 live=json.loads(result.stdout);accept_live(p,prior,v,live)
 (H/'freeze-live.json').write_text(json.dumps(live,indent=2)+'\n')
 p.pop('predecessor_pending');p.pop('predecessor_pending_plan_sha256')
 p.update(method_only_draft=False,previous_registry_event=live['tail'],previous_registry_sha256=live['registry_sha256'],
  method_checks_sha256=sha(H/'method-checks.json'),predecessor=dict(label=prior['label'],plan_sha256=sha(P/'window-plan.json'),
  strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],actual_exit_code=0,workload_passed=True,independent_retirement_verified=True),
  analysis_source_sha256={str(f.relative_to(R)):sha(f)for f in H.glob('*.py')})
 spec=importlib.util.spec_from_file_location('hc_keeper',H/'window-runner.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 m.validate_scope(p,H/'not-created')
 raw=(json.dumps(p,sort_keys=True,indent=2)+'\n').encode()
 (H/'window-plan.json').write_bytes(raw);(H/'window-plan.sha256').write_text(hashlib.sha256(raw).hexdigest()+'\n')
 print(json.dumps(dict(label=p['label'],plan_sha256=hashlib.sha256(raw).hexdigest(),GPU_started=False,predecessor_release_verified=True,cases=p['cases'])))
if __name__=='__main__':main()
