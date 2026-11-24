# SPDX-License-Identifier: MIT
"""Freeze only the verified normal artifact, after fresh read-only live gates."""
import hashlib,importlib.util,json,shutil,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];BUILD=H.parent/'r886-q8-weight-hint-normal-build-retry'
read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert not(H/'window-plan.json').exists(),'No implicit refreeze'
p=read(H/'method-draft.json');checks=read(H/'method-checks.json')
assert checks['passed']and checks['CPU_only']and not checks['GPU_used']
assert checks['plan_sha256']==sha(H/'method-draft.json')and set(checks['unchanged_owned_helpers'])=={'sha_file', 'group_members', 'run_command', 'retire_group', 'precheck', 'kfd', 'abort_signal', 'save', 'observe', 'stat', 'owned_kfd_snapshot', 'proc_start', 'receive_plan', 'now', 'event', 'proc_group', 'thermal', 'validate_preflight', 'digest'}
assert checks['actual_nonzero_child_exit_preserved']and checks['only_private_preflight_env_removed_from_main']
assert read(H/'method-corrected-thermal/result.json')['exit_code']==0
for n,pin in checks['source_sha256'].items():assert sha(H/n)==pin,n
for n,path in p['local_inputs'].items():assert sha(R/path)==p['staged_sha256'][n]and(R/path).stat().st_size==p['staged_sizes'][n],n
static=read(H/'actual-normal-artifact-static.json');assert static['passed']and static['original_private_CU_image_refused']
assert static['binary_sha256']==p['staged_sha256']['fixture-model']
bp=read(BUILD/'masked-build-plan.json');v=read(BUILD/'verification.json');external=read(BUILD/'external-check.json');base=BUILD/bp['label']
assert v['passed']and v['external_passed']and external['passed']
assert read(BUILD/'external-check-exit.json')['actual_exit_code']==0
assert sha(base/'strong-closure.json')==v['strong_sha256']and sha(base/'release.json')==v['release_sha256']
strong=read(base/'strong-closure.json');release=read(base/'release.json');admission=read(base/'admission.json')
assert strong['passed']and release['passed']and release['future_grant']is False
assert release['strong_closure_sha256']==v['strong_sha256']
assert len(strong['artifact_hashes'])==v['artifact_hashes_verified']==7662
for n,pin in strong['artifact_hashes'].items():assert sha(base/n)==pin,n
assert sha(base/'workspace/build/build-receipt.json')==p['build_proof_sha256']
tail=external['registry_tail'];p['previous_registry_event']=tail
source=(H/'window-runner.py').read_text().split("if __name__ == '__main__':")[0]
source+='\nimport shutil\nsignal.alarm(40)\np='+repr(p)+'\nprior='+repr(dict(root=str(Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/bp['label']),
 receipt_sha256=v['release_sha256'],strong_sha256=v['strong_sha256'],admission=admission,identities=strong['owned_identities']))+'\n'+r'''
base=Path(prior['root'])
assert sha_file(base/'release.json')==prior['receipt_sha256']and sha_file(base/'strong-closure.json')==prior['strong_sha256']
a=prior['admission']
for identity in [{'pid':a['supervisor_pid'],'start_ticks':a['supervisor_start_ticks']},*prior['identities']]:
 path=Path('/proc',str(identity['pid']),'stat')
 try:fields=path.read_text().rsplit(') ',1)[1].split()
 except(FileNotFoundError,ProcessLookupError):continue
 assert fields[0]in('Z','X')or int(fields[19])!=identity['start_ticks'],'Build identity remains live'
for item in prior['identities']:assert not group_members(item['process_group'])
raw=Path(p['registry_path']).read_bytes();assert json.loads(raw.splitlines()[-1])==p['previous_registry_event']
p['previous_registry_sha256']=digest(raw);before=precheck(p)
assert not(Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']).exists()
assert shutil.disk_usage(Path(p['registry_path']).parents[3]).free>=p['min_disk_free_bytes']
precheck(p,before)
cache={}
for f in sorted(Path(p['normal_cache']['root']).rglob('*')):
 if f.is_file():cache[str(f.relative_to(p['normal_cache']['root']))]=stat(f)
print(json.dumps(dict(passed=True,tail=p['previous_registry_event'],registry_sha256=digest(before),
 sensors=thermal(p['cpu_limit_mc']),cache_inventory=cache,original_build_retired=True,
 GPU_started=False,remote_stage=False,future_grant=False)))
'''
argv=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
result=subprocess.run(argv,input=source.encode(),capture_output=True,timeout=55)
(H/'freeze-lookup.json').write_text(json.dumps(dict(actual_exit_code=result.returncode,stdout=result.stdout.decode(errors='replace'),stderr=result.stderr.decode(errors='replace'),remote_source_sha256=hashlib.sha256(source.encode()).hexdigest()),indent=2)+'\n')
assert result.returncode==0,result.stderr.decode(errors='replace')
live=json.loads(result.stdout);assert live['passed']and live['tail']==tail and live['cache_inventory']==p['normal_cache']['inventory_before']
p.pop('predecessor_pending');p.update(method_only_draft=False,previous_registry_sha256=live['registry_sha256'],
 predecessor=dict(label=bp['label'],plan_sha256=sha(BUILD/'masked-build-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],workload_passed=True,independent_retirement_verified=True),
 method_checks_sha256=sha(H/'method-checks.json'),analysis_source_sha256={str(f.relative_to(R)):sha(f)for f in H.glob('*.py')},source_has_frozen_uncommitted_qualification_updates=True)
spec=importlib.util.spec_from_file_location('normal_model_keeper',H/'window-runner.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.validate_scope(p,H/'not-created')
(H/'window-plan.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n');(H/'window-plan.sha256').write_text(sha(H/'window-plan.json')+'\n')
(H/'freeze-live.json').write_text(json.dumps(live,indent=2)+'\n')
print(json.dumps(dict(passed=True,plan_sha256=sha(H/'window-plan.json'),admitted=False,remote_stage=False,future_grant=False)))
