# SPDX-License-Identifier: MIT
"""Freeze after fresh exact R897 release/retirement and live device guards."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent
R=H.parents[2]
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
read=lambda p:json.loads(p.read_bytes())
assert not(H/'window-plan.json').exists(),'Never refreeze an existing scope'
checks=read(H/'scope-method-checks.json');assert checks['passed']and checks['CPU_only']
for n,pin in checks['source_sha256'].items():assert sha(H/n)==pin,n
p=read(H/'validation-fixture.json');assert p.pop('test_fixture_only_not_admission')is True
s=importlib.util.spec_from_file_location('numerical_scope',H/'window-runner.py')
m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
m.validate(p)
tree=ast.parse(m.HELPER_SOURCE)
names=('digest','sha_file','stat','kfd','group_members','thermal','precheck')
functions={n.name:ast.get_source_segment(m.HELPER_SOURCE,n)for n in tree.body
           if isinstance(n,ast.FunctionDef)and n.name in names}
prior=H.parent/'r906-original-f32-final-qualification/lie-original-f32-final-qualification-20261109-r906'
ad=read(prior/'admission.json');strong=read(prior/'strong-closure.json')
source='import hashlib,json,shutil\nfrom pathlib import Path\n'
source+='\n\n'.join(functions[n]for n in names)+'\np='+repr(p)+'\nad='+repr(ad)+'\nowned='+repr(strong['owned_identities'])+'\n'
source+=r'''
registry=Path(p['registry_path']).read_bytes()
assert json.loads(registry.splitlines()[-1])==p['previous_registry_event']
p['previous_registry_sha256']=digest(registry)
before=precheck(p)
for row in [dict(pid=ad['supervisor_pid'],start_ticks=ad['supervisor_start_ticks']),*owned]:
 path=Path('/proc',str(row['pid']),'stat')
 if path.exists():assert int(path.read_text().rsplit(') ',1)[1].split()[19])!=row['start_ticks']
 if 'process_group'in row:assert not group_members(row['process_group'])
assert not(Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']).exists()
assert shutil.disk_usage(Path(p['registry_path']).parent).free>=p['min_disk_free_bytes']
pins=[]
for row in p['installed_files']:
 path=Path(row['path']);assert sha_file(path)==row['sha256'],row['path']
 pins.append(dict(path=row['path'],bytes=path.stat().st_size,sha256=row['sha256']))
cache={}
base=Path(p['normal_cache']['root'])
for path in sorted(base.rglob('*')):
 if path.is_file():cache[str(path.relative_to(base))]=stat(path)
precheck(p,before)
print(json.dumps(dict(passed=True,cache_inventory=cache,installed_files=pins,previous_registry_sha256=digest(before),temperatures=thermal(p['cpu_limit_mc']),keeper_and_owned_groups_retired=True,KFD_empty=True,model_metadata_unchanged=True,remote_stage=False,admitted=False,GPU_used=False,future_grant=False)))
'''
result=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes',
    'paperboy@192.168.5.157','env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -'],
    input=source.encode(),capture_output=True,timeout=45)
for suffix,raw in [('stdout',result.stdout),('stderr',result.stderr)]:
    (H/('freeze-live.'+suffix)).write_bytes(raw)
(H/'freeze-live-exit.json').write_text(json.dumps(dict(actual_exit_code=result.returncode,source_sha256=sha(Path(__file__)),remote_source_sha256=hashlib.sha256(source.encode()).hexdigest(),GPU_used=False,remote_stage=False,future_grant=False))+'\n')
assert result.returncode==0,result.stderr.decode(errors='replace')
fresh=json.loads(result.stdout);assert fresh['passed']
p['installed_files']=fresh['installed_files']
p['normal_cache']['inventory_before']=fresh['cache_inventory']
p['previous_registry_sha256']=fresh['previous_registry_sha256']
p['source_commit']=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True,check=True).stdout.strip()
p['freeze_evidence_sha256']=sha(H/'freeze-live.stdout')
m.validate(p)
raw=(json.dumps(p,indent=2)+'\n').encode()
(H/'window-plan.json').write_bytes(raw)
(H/'window-plan.sha256').write_text(hashlib.sha256(raw).hexdigest()+'\n')
(H/'launcher-inputs.json').write_text(json.dumps({name:sha(H/name)for name in ['window-plan.json','window-plan.sha256','launch-window.py','drive-window.py','scope-method-checks.json']},indent=2)+'\n')
print(json.dumps(dict(frozen=True,plan_sha256=hashlib.sha256(raw).hexdigest(),model_processes=14,admitted=False,GPU_used=False,future_grant=False)))
