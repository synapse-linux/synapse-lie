# SPDX-License-Identifier: MIT
"""Freeze normal delivery after exact R626 closure and fresh read-only gates."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent;R=H.parents[2]
P=H.parent/'r626-hc-down-buffer-component'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def validate_external_binding(source,plan):
    tree=ast.parse(source)
    assignments={n.targets[0].id:n.value for n in tree.body if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)}
    for name,want in [('base','/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+plan['label']),('registry',plan['registry_path'])]:
        value=assignments[name]
        assert isinstance(value,ast.Call) and isinstance(value.func,ast.Name) and value.func.id=='Path'
        assert len(value.args)==1 and ast.literal_eval(value.args[0])==want,name
def local_ready():
    p=read(H/'method-draft.json');checks=read(H/'method-checks.json')
    assert checks['passed'] and checks['CPU_only'] and not checks['GPU_used']
    assert checks['plan_sha256']==sha(H/'method-draft.json')
    assert len(checks['negative_controls'])>=208 and len(checks['unchanged_owned_helpers'])==24
    for flag in ('owned_helpers_and_main_flow_preserved','actual_nonzero_child_exit_preserved','complete_archive_roundtrip','all_declared_frontiers_and_complete_output_arrays_exercised','declared_review_deadline_enforced'):
        assert checks[flag],flag
    thermal=read(H/'method-thermal/result.json')
    assert thermal['exit_code']==thermal['child_exit_code']==0 and thermal['reason'] is None
    for name,want in checks['source_sha256'].items():assert sha(H/name)==want,name
    for key,name in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:assert p[key]==sha(H/name),name
    for name,path in p['local_inputs'].items():
        assert sha(R/path)==p['staged_sha256'][name],name
        assert (R/path).stat().st_size==p['staged_sizes'][name],name
    for name,want in p['source_sha256'].items():assert sha(R/name)==want,name
    assert sha(R/p['base_preparation_receipt'])==p['base_preparation_receipt_sha256']
    prep=H.parent/'r627-ssm-lds-layout-normal-preparation'
    assert sha(prep/'build-receipt.json')==p['build_receipt_sha256']
    assert read(prep/'preparation-check.json')['passed']
    assert read(prep/'result.json')['CTests']['total']==80
    assert p['predecessor_pending_plan_sha256']==sha(P/'window-plan.json')
    validate_external_binding((H/'external-check.py').read_text(),p)
    return p
def closed_predecessor(p):
    prior=read(P/'window-plan.json');v=read(P/'verification.json')
    external=read(P/'external-check.json');driver=read(P/'actual-window-driver-result.json')
    root=P/prior['label'];strong=read(root/'strong-closure.json');release=read(root/'release.json')
    assert driver['actual_child_exit_code']==v['actual_launch_exit']==0
    assert not driver['timeout'] and driver['error'] is None
    assert v['passed'] and v['external_passed'] and external['passed']
    assert sha(P/'external-check.py')==prior['external_checker_sha256']==prior['analysis_source_sha256'][str((P/'external-check.py').relative_to(R))]
    assert strong['passed'] and release['passed'] and strong['independent_review_exit_code']==0
    assert not any(strong.get(k) for k in ('retirement_errors','closure_error','model_error'))
    assert len(external['scans'])==2 and all(not s['kfd'] and not s['owned_pids'] and not any(s['groups'].values()) for s in external['scans'])
    assert strong['plan_sha256']==release['plan_sha256']==sha(P/'window-plan.json')
    assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
    assert sha(root/'release.json')==v['release_sha256']==external['release_sha256']
    assert release['future_grant'] is False and release['lease_policy']=='owner-waived-five-fds'
    assert strong['commands']==[dict(case=c,index=i,actual_exit_code=0) for i,c in enumerate(prior['cases'])]
    replay=read(P/'remote-full-array-replay.json')
    assert replay['passed'] and replay['identical_to_frozen_review']
    assert replay['artifact_hashes_verified']==strong['artifact_hashes']
    assert len(strong['artifact_hashes'])==v['artifact_hashes_verified']==33
    local=0
    for name,want in strong['artifact_hashes'].items():
        if name=='operand-buffer/arrays.bin.gz':
            assert read(P/'result.json')['raw_archive']['sha256']==want
        else:
            assert sha(root/name)==want,name;local+=1
    assert local==32 and p['predecessor_pending']==prior['label']
    return prior,v
def accept_live(p,prior,v,live):
    assert live['boot_id']==p['boot_id'] and not live['kfd']
    tail=live['tail']
    assert tail['boot_id']==p['boot_id'] and tail['event']=='window_release' and tail['label']==prior['label']
    assert live['strong_sha256']==v['strong_sha256']==tail['strong_closure_sha256']
    assert live['release_sha256']==v['release_sha256']==tail['receipt_sha256']
    assert tail['receipt']=='/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+prior['label']+'/release.json'
    assert tail['future_grant'] is False and live['model_stat']==p['model_assets']['qwen']['stat']
    assert live['memory_available_kib']>=p['min_memory_available_kib']
    assert live['disk_free_bytes']>=p['min_disk_free_bytes']
    assert live['CPU_mC'] and all(-20000<v<=p['cpu_limit_mc'] for v in live['CPU_mC'])
    assert live['profiler_sha256']==p['profiler_sha256']
    assert live['installed_files']=={x['path']:x['sha256'] for x in p['installed_files']}
    assert live['storage']==p['expected_source_storage']
def main():
    assert not (H/'window-plan.json').exists()
    p=local_ready();prior,v=closed_predecessor(p)
    source=(H/'window-runner.py').read_text().split("if __name__ == '__main__':")[0]
    code=source+'\nsignal.alarm(30)\np='+repr(p)+"\nraw=Path(p['registry_path']).read_bytes();tail=json.loads(raw.splitlines()[-1]);receipt=Path(tail['receipt'])\np['previous_registry_sha256']=digest(raw);p['previous_registry_event']=tail\nprecheck(p)\ncpu=[int(t.read_text())for d in Path('/sys/class/hwmon').glob('hwmon*')if(d/'name').exists()and(d/'name').read_text().strip()=='k10temp'for t in d.glob('temp*_input')]\nprint(json.dumps(dict(boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),registry_sha256=digest(raw),tail=tail,strong_sha256=sha_file(receipt.parent/'strong-closure.json'),release_sha256=sha_file(receipt),kfd=kfd(),model_stat=stat(p['model_path']),memory_available_kib=next(int(x.split()[1])for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')),disk_free_bytes=shutil.disk_usage(receipt.parent).free,CPU_mC=cpu,profiler_sha256=sha_file(p['profiler_path']),installed_files={x['path']:sha_file(x['path'])for x in p['installed_files']},storage=inspect(p))))\n"
    result=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157','python3 -B -'],input=code,text=True,capture_output=True,timeout=45)
    with (H/'freeze-lookup.json').open('x') as f:json.dump(dict(actual_exit_code=result.returncode,stdout=result.stdout,stderr=result.stderr),f,indent=2)
    assert result.returncode==0,result.stderr
    live=json.loads(result.stdout);accept_live(p,prior,v,live)
    (H/'freeze-live.json').write_text(json.dumps(live,indent=2)+'\n')
    p.pop('predecessor_pending');p.pop('predecessor_pending_plan_sha256')
    p.update(method_only_draft=False,previous_registry_event=live['tail'],previous_registry_sha256=live['registry_sha256'],
        method_checks_sha256=sha(H/'method-checks.json'),
        predecessor=dict(label=prior['label'],plan_sha256=sha(P/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],workload_passed=True,actual_exit_code=0,independent_retirement_verified=True),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
        source_has_frozen_uncommitted_qualification_updates=True,
        analysis_source_sha256={str(path.relative_to(R)):sha(path) for path in H.glob('*.py')})
    spec=importlib.util.spec_from_file_location('normal_layout_keeper',H/'window-runner.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.validate_scope(p,H/'not-created')
    raw=(json.dumps(p,sort_keys=True,indent=2)+'\n').encode()
    with (H/'window-plan.json').open('xb') as f:f.write(raw)
    (H/'window-plan.sha256').write_text(hashlib.sha256(raw).hexdigest()+'\n')
    print(json.dumps(dict(label=p['label'],plan_sha256=hashlib.sha256(raw).hexdigest(),GPU_started=False,predecessor_release_verified=True,cases=p['cases'])))
if __name__=='__main__':main()
