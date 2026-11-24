# SPDX-License-Identifier: MIT
"""Freeze the exact six canonical walks after fresh R887 retirement/live gates."""
import hashlib,importlib.util,json,shutil,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];PRIOR=H.parent/'r887-q8-normal-delivery-model-gates'
read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert not(H/'window-plan.json').exists(),'No implicit refreeze'
p=read(H/'method-draft.json');checks=read(H/'method-checks.json')
assert checks['passed']and checks['CPU_only']and not checks['GPU_used']
assert checks['plan_sha256']==sha(H/'method-draft.json')and len(checks['unchanged_owned_helpers'])==18
assert checks['actual_nonzero_child_exit_preserved']and checks['saved_full128_frontier_walk_replayed']and checks['canonical_reader_byte_exact']
assert read(H/'method-thermal/result.json')['exit_code']==0
for n,pin in checks['source_sha256'].items():assert sha(H/n)==pin,n
for n,path in p['local_inputs'].items():assert sha(R/path)==p['staged_sha256'][n]and(R/path).stat().st_size==p['staged_sizes'][n],n
assert read(H/'intake.json')['original38_images_exact_in_both']and read(H/'intake.json')['frontend_link_object_coordinates_identical']
prior=read(PRIOR/'window-plan.json');v=read(PRIOR/'verification.json');e=read(PRIOR/'external-check.json');base=PRIOR/prior['label']
assert v['passed']and v['external_passed']and e['passed']and read(PRIOR/'external-check-exit.json')['actual_exit_code']==0
assert sha(base/'strong-closure.json')==v['strong_sha256']and sha(base/'release.json')==v['release_sha256']
s=read(base/'strong-closure.json');release=read(base/'release.json');admission=read(base/'admission.json')
assert s['passed']and release['passed']and release['future_grant']is False
assert release['strong_closure_sha256']==v['strong_sha256']and len(s['artifact_hashes'])==v['artifact_hashes_verified']==221
for n,pin in s['artifact_hashes'].items():assert sha(base/n)==pin,n
q=read(PRIOR/'qualification.json');assert q['passed']and q['actual_AR_hint_GPU_calls']==192 and q['actual_MTP_hint_calls']==0
assert sha(PRIOR/'qualification.json')==p['route_qualification']['qualification_sha256']
assert p['staged_sha256']['fixture-candidate']==q['actual_normal_binary_sha256']
tail=e['registry_tail'];p['previous_registry_event']=tail
source=(H/'window-runner.py').read_text().split("if __name__ == '__main__':")[0]
source+='\nimport shutil\nsignal.alarm(40)\np='+repr(p)+'\nprior='+repr(dict(root=str(Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/prior['label']),
 release_sha256=v['release_sha256'],strong_sha256=v['strong_sha256'],admission=admission,identities=s['owned_identities']))+'\n'+r'''
base=Path(prior['root']);assert sha_file(base/'release.json')==prior['release_sha256']and sha_file(base/'strong-closure.json')==prior['strong_sha256']
a=prior['admission']
for identity in [{'pid':a['supervisor_pid'],'start_ticks':a['supervisor_start_ticks']},*prior['identities']]:
 path=Path('/proc',str(identity['pid']),'stat')
 try:fields=path.read_text().rsplit(') ',1)[1].split()
 except(FileNotFoundError,ProcessLookupError):continue
 assert fields[0]in('Z','X')or int(fields[19])!=identity['start_ticks'],'Prior own identity remains live'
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
 sensors=thermal(p['cpu_limit_mc']),cache_inventory=cache,prior_owned_work_retired=True,
 GPU_started=False,remote_stage=False,future_grant=False)))
'''
argv=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
r=subprocess.run(argv,input=source.encode(),capture_output=True,timeout=55)
(H/'freeze-lookup.json').write_text(json.dumps(dict(actual_exit_code=r.returncode,stdout=r.stdout.decode(errors='replace'),stderr=r.stderr.decode(errors='replace'),remote_source_sha256=hashlib.sha256(source.encode()).hexdigest()),indent=2)+'\n')
assert r.returncode==0,r.stderr.decode(errors='replace')
live=json.loads(r.stdout);assert live['passed']and live['tail']==tail and live['cache_inventory']==p['normal_cache']['inventory_before']
p.pop('predecessor_pending');p.update(method_only_draft=False,previous_registry_sha256=live['registry_sha256'],
 predecessor=dict(label=prior['label'],plan_sha256=sha(PRIOR/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],workload_passed=True,independent_retirement_verified=True),
 method_checks_sha256=sha(H/'method-checks.json'),analysis_source_sha256={str(f.relative_to(R)):sha(f)for f in H.glob('*.py')},source_has_frozen_uncommitted_qualification_updates=True)
spec=importlib.util.spec_from_file_location('canonical_normal_keeper',H/'window-runner.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);m.validate_scope(p,H/'not-created')
(H/'window-plan.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n');(H/'window-plan.sha256').write_text(sha(H/'window-plan.json')+'\n')
(H/'freeze-live.json').write_text(json.dumps(live,indent=2)+'\n');print(json.dumps(dict(passed=True,plan_sha256=sha(H/'window-plan.json'),admitted=False,remote_stage=False,future_grant=False)))
