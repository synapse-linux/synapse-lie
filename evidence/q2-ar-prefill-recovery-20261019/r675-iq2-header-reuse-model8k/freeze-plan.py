# SPDX-License-Identifier: MIT
"""Freeze one matched IQ2 header-reuse model screen after verified R673 release and fresh live state."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
P = H.parent / 'r673-iq2-header-reuse-component'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def validate_external_binding(source,plan):
    tree=ast.parse(source);assignments={n.targets[0].id:n.value for n in tree.body if isinstance(n,ast.Assign)and len(n.targets)==1 and isinstance(n.targets[0],ast.Name)}
    for name,want in [('base','/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/'+plan['label']),('registry',plan['registry_path'])]:
        value=assignments[name];assert isinstance(value,ast.Call)and isinstance(value.func,ast.Name)and value.func.id=='Path'
        assert len(value.args)==1 and ast.literal_eval(value.args[0])==want,name


def local_ready():
    plan, checks = read(H/'method-draft.json'), read(H/'method-checks.json')
    thermal=read(H/'method-r2-thermal/result.json')
    assert checks['passed']and checks['CPU_only']and not checks['GPU_used']
    assert checks['plan_sha256']==sha(H/'method-draft.json')
    assert len(checks['negative_controls'])>=203 and len(checks['unchanged_owned_helpers'])==24
    assert checks['owned_helpers_and_main_flow_preserved']and checks['actual_nonzero_child_exit_preserved']
    assert checks['complete_archive_roundtrip']and checks['all_declared_frontiers_and_complete_output_arrays_exercised']
    assert thermal['exit_code']==thermal['child_exit_code']==0 and thermal['reason']is None
    for n,d in checks['source_sha256'].items():assert sha(H/n)==d,n
    for k,n in [('runner_source_sha256','window-runner.py'),('launcher_sha256','launch-window.py'),('local_driver_sha256','drive-window.py'),('external_checker_sha256','external-check.py')]:assert plan[k]==sha(H/n),n
    for n,path in plan['local_inputs'].items():
        assert sha(R/path)==plan['staged_sha256'][n],n
        assert (R/path).stat().st_size==plan['staged_sizes'][n],n
    for n,d in plan['source_sha256'].items():assert sha(R/n)==d,n
    build_path=R/plan['base_preparation_receipt']
    assert sha(build_path)==plan['build_receipt_sha256']
    assert plan['predecessor_pending_plan_sha256']==sha(P/'window-plan.json')
    validate_external_binding((H/'external-check.py').read_text(),plan)
    return plan



def closed_predecessor(plan):
    prior,verified=read(P/'window-plan.json'),read(P/'verification.json')
    external=read(P/'external-check.json');driver=read(P/'actual-window-driver-result.json')
    root=P/prior['label'];strong_path,release_path=root/'strong-closure.json',root/'release.json'
    strong,release=read(strong_path),read(release_path)
    assert not driver['timeout']and driver['error']is None
    assert driver['actual_child_exit_code']==verified['actual_launch_exit']==0
    assert verified['passed']and verified['external_passed']and external['passed']
    assert sha(P/'external-check.py')==prior['external_checker_sha256']
    assert not strong.get('retirement_errors')and not strong.get('closure_error')and not strong.get('model_error')
    assert len(external['scans'])==2
    assert all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in external['scans'])
    assert strong['plan_sha256']==release['plan_sha256']==sha(P/'window-plan.json')
    assert sha(strong_path)==verified['strong_sha256']==release['strong_closure_sha256']
    assert sha(release_path)==verified['release_sha256']==external['release_sha256']
    assert release['future_grant']is False and release['lease_policy']=='owner-waived-five-fds'
    assert strong['passed']and release['passed']and strong['independent_review_exit_code']==0
    assert strong['commands']==[dict(case=c,index=i,actual_exit_code=0)for i,c in enumerate(prior['cases'])]
    replay=read(P/'remote-full-array-replay.json')
    assert read(P/'remote-full-array-replay-exit.json')['actual_exit_code']==0
    assert replay['passed']and replay['identical_to_frozen_review']and replay['full_array_cpu_replay']['passed']
    assert replay['artifact_hashes_reverified_after_replay']and verified['full_array_CPU_replay']
    assert len(replay['artifact_hashes_verified'])==verified['artifact_hashes_verified']==len(strong['artifact_hashes'])==86
    assert replay['artifact_hashes_verified']==strong['artifact_hashes']==plan['predecessor_artifact_hashes']
    for name,want in strong['artifact_hashes'].items():
        if name.endswith('/arrays.bin.gz'):continue
        assert sha(root/name)==want,name
    assert plan['predecessor_pending']==prior['label']
    return prior,verified



def accept_live(plan, prior, verified, live):
    assert live['boot_id'] == plan['boot_id'] and not live['kfd']
    tail = live['tail']
    assert tail['boot_id'] == plan['boot_id']
    assert tail['event'] == 'window_release' and tail['label'] == prior['label']
    assert live['strong_sha256'] == verified['strong_sha256'] == tail['strong_closure_sha256']
    assert live['release_sha256'] == verified['release_sha256'] == tail['receipt_sha256']
    expected_receipt = '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + prior['label'] + '/release.json'
    assert tail['receipt'] == expected_receipt and tail['future_grant'] is False
    assert live['model_stat'] == plan['model_assets']['qwen']['stat']
    assert live['memory_available_kib'] >= plan['min_memory_available_kib']
    assert live['disk_free_bytes'] >= plan['min_disk_free_bytes']
    assert live['CPU_mC'] and all(-20000 < value <= plan['cpu_limit_mc'] for value in live['CPU_mC'])
    assert live['profiler_sha256']==plan['profiler_sha256']
    assert live['installed_files']=={x['path']:x['sha256']for x in plan['installed_files']}
    assert live['storage']==plan['expected_source_storage']
    assert live['predecessor_artifacts']==plan['predecessor_artifact_hashes']


def main():
    assert not (H / 'window-plan.json').exists()
    plan = local_ready()
    assert read(H/'freeze-checks.json')['passed']
    prior, verified = closed_predecessor(plan)
    source=(H/'window-runner.py').read_text().split("if __name__ == '__main__':")[0]
    code=source+'\nsignal.alarm(30)\np='+repr(plan)+"\nraw=Path(p['registry_path']).read_bytes();tail=json.loads(raw.splitlines()[-1]);receipt=Path(tail['receipt'])\np['previous_registry_sha256']=digest(raw);p['previous_registry_event']=tail\nprecheck(p)\ncpu=[int(t.read_text())for d in Path('/sys/class/hwmon').glob('hwmon*')if(d/'name').exists()and(d/'name').read_text().strip()=='k10temp'for t in d.glob('temp*_input')]\nprint(json.dumps(dict(boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),registry_sha256=digest(raw),tail=tail,strong_sha256=sha_file(receipt.parent/'strong-closure.json'),release_sha256=sha_file(receipt),kfd=kfd(),model_stat=stat(p['model_path']),memory_available_kib=next(int(x.split()[1])for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')),disk_free_bytes=shutil.disk_usage(receipt.parent).free,CPU_mC=cpu,profiler_sha256=sha_file(p['profiler_path']),installed_files={x['path']:sha_file(x['path'])for x in p['installed_files']},storage=inspect(p),predecessor_artifacts={name:sha_file(receipt.parent/name)for name in p['predecessor_artifact_hashes']})))\n"
    result = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
        '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157', 'python3 -B -'],
        input=code, text=True, capture_output=True, timeout=45)
    with (H / 'freeze-lookup.json').open('x') as stream:
        json.dump(dict(actual_exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr), stream, indent=2)
    assert result.returncode == 0, result.stderr
    live = json.loads(result.stdout)
    accept_live(plan, prior, verified, live)
    with (H / 'freeze-live.json').open('x') as stream:
        json.dump(live, stream, indent=2)
        stream.write('\n')
    plan.pop('predecessor_pending')
    plan.pop('predecessor_pending_plan_sha256')
    plan.update(method_only_draft=False, previous_registry_event=live['tail'],
        previous_registry_sha256=live['registry_sha256'], method_checks_sha256=sha(H / 'method-checks.json'),
        predecessor=dict(label=prior['label'], plan_sha256=sha(P / 'window-plan.json'),
            strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'],
            workload_passed=verified['passed'], actual_exit_code=verified['actual_launch_exit'],
            independent_retirement_verified=True),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
        source_has_frozen_uncommitted_qualification_updates=True,
        analysis_source_sha256={str(path.relative_to(R)):sha(path) for path in H.glob('*.py')})
    spec = importlib.util.spec_from_file_location('reuse4_scope', H / 'window-runner.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    runner.validate_scope(plan, H / 'not-created')
    raw = (json.dumps(plan, sort_keys=True, indent=2) + '\n').encode()
    with (H / 'window-plan.json').open('xb') as stream:
        stream.write(raw)
    digest = hashlib.sha256(raw).hexdigest()
    with (H / 'window-plan.sha256').open('x') as stream:
        stream.write(digest + '\n')
    print(json.dumps(dict(label=plan['label'], plan_sha256=digest, GPU_started=False,
                         predecessor_release_verified=True, cases=plan['cases'])))


if __name__ == '__main__':
    main()
