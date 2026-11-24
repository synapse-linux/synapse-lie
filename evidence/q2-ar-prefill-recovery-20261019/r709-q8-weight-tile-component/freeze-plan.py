# SPDX-License-Identifier: MIT
"""Freeze this one original-Q8 component scope after fresh read-only gates."""
import ast
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

H = Path(__file__).resolve().parent
R = H.parents[2]
P = H.parent / 'r707-hc-down-rowpair-component'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def validate_external_binding(source, plan):
    assignments = {n.targets[0].id: n.value for n in ast.parse(source).body
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)}
    for name, expected in [('base', '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + plan['label']),
                           ('registry', plan['registry_path'])]:
        node = assignments[name]
        assert isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'Path'
        assert len(node.args) == 1 and ast.literal_eval(node.args[0]) == expected


def local_ready():
    plan, checks = read(H / 'method-draft.json'), read(H / 'method-checks.json')
    reader=read(H/'reader-verification.json')
    assert reader['passed']and reader['CPU_only']and not reader['GPU_used']and reader['negative_controls']>=100
    for name,digest in reader['source_sha256'].items():assert sha(R/name)==digest,name
    assert read(H/'reader-tests-r2-thermal/result.json')['exit_code']==0
    thermal = read(H / 'method-thermal/result.json')
    assert checks['passed'] and checks['CPU_only'] and not checks['GPU_used']
    assert checks['plan_sha256'] == sha(H / 'method-draft.json') and len(checks['negative_controls']) >= 60
    assert checks['owned_helpers_and_main_flow_preserved'] and checks['actual_nonzero_child_exit_preserved']
    assert checks['unchanged_owned_helpers']
    assert thermal['exit_code'] == thermal['child_exit_code'] == 0 and thermal['reason'] is None
    for name, digest in checks['source_sha256'].items():
        assert sha(H / name) == digest
    for field, name in [('runner_source_sha256', 'window-runner.py'), ('launcher_sha256', 'launch-window.py'),
                         ('local_driver_sha256', 'drive-window.py'), ('external_checker_sha256', 'external-check.py')]:
        assert plan[field] == sha(H / name)
    for name, path in plan['local_inputs'].items():
        assert sha(R / path) == plan['staged_sha256'][name] and (R / path).stat().st_size == plan['staged_sizes'][name]
    for name, digest in plan['source_sha256'].items():
        assert sha(R / name) == digest
    assert sha(H / 'build-result.json') == plan['prior_CPU_static_preparation_sha256']
    assert plan['predecessor_pending_plan_sha256'] == sha(P / 'window-plan.json')
    validate_external_binding((H / 'external-check.py').read_text(), plan)
    return plan


def closed_predecessor(plan):
    prior, verified = read(P/'window-plan.json'), read(P/'verification.json')
    result, replay = read(P/'result.json'), read(P/'remote-full-array-replay.json')
    root = P/prior['label']
    strong, release = read(root/'strong-closure.json'), read(root/'release.json')
    external, driver = read(P/'external-check.json'), read(P/'actual-window-driver-result.json')
    assert verified['passed'] and result['passed'] and replay['passed']
    assert replay['identical_to_frozen_review'] and replay['artifact_hashes_reverified_after_replay']
    assert driver['actual_child_exit_code']==verified['actual_launch_exit']==0 and not driver['timeout']
    assert read(P/'publication-verification.json')['passed'] and verified['external_passed'] and external['passed']
    assert sha(P/'external-check.py')==prior['external_checker_sha256']
    assert strong['plan_sha256']==release['plan_sha256']==sha(P/'window-plan.json')
    assert sha(root/'strong-closure.json')==verified['strong_sha256']==release['strong_closure_sha256']==result['receipt']['strong_sha256']
    assert sha(root/'release.json')==verified['release_sha256']==external['release_sha256']==result['receipt']['release_sha256']
    assert strong['passed'] and release['passed'] and strong['independent_review_exit_code']==0
    assert strong['commands']==[dict(case=c,index=i,actual_exit_code=0)for i,c in enumerate(prior['cases'])]
    assert not strong.get('error') and not release['future_grant'] and release['lease_policy']=='owner-waived-five-fds'
    assert len(external['scans'])==2
    assert all(not x['owned_pids'] and not x['kfd'] and not any(x['groups'].values()) for x in external['scans'])
    assert len(strong['artifact_hashes'])==verified['artifact_hashes_verified']==29
    assert strong['artifact_hashes']==plan['predecessor_artifact_hashes']==replay['artifact_hashes_verified']
    assert replay['full_array_cpu_replay']==read(root/'independent-review.json')
    for name,want in strong['artifact_hashes'].items():
        if Path(name).name!='arrays.bin.gz':assert sha(root/name)==want,name
    assert plan['predecessor_pending']==prior['label']
    return prior, verified


def accept_live(plan, prior, verified, live):
    assert live['boot_id'] == plan['boot_id'] and not live['kfd']
    assert isinstance(live['numpy_version'], str) and 0 < len(live['numpy_version']) < 128
    tail = live['tail']
    assert tail['boot_id'] == plan['boot_id'] and tail['event'] == 'window_release' and tail['label'] == prior['label']
    assert live['strong_sha256'] == verified['strong_sha256'] == tail['strong_closure_sha256']
    assert live['release_sha256'] == verified['release_sha256'] == tail['receipt_sha256']
    assert tail['receipt'] == '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + prior['label'] + '/release.json'
    assert tail['future_grant'] is False and live['model_stat'] == plan['model_assets']['qwen']['stat']
    assert live['memory_available_kib'] >= plan['min_memory_available_kib'] and live['disk_free_bytes'] >= plan['min_disk_free_bytes']
    assert live['CPU_mC'] and all(-20000 < v <= plan['cpu_limit_mc'] for v in live['CPU_mC'])
    assert live['installed_files'] == {v['path']: v['sha256'] for v in plan['installed_files']}


def main():
    assert not (H / 'window-plan.json').exists()
    plan = local_ready()
    assert read(H / 'freeze-checks.json')['passed']
    prior, verified = closed_predecessor(plan)
    source = (H / 'window-runner.py').read_text().split("if __name__ == '__main__':")[0]
    code = source + '\nimport shutil,numpy as np\nsignal.alarm(30)\np=' + repr(plan) + '''
raw=Path(p['registry_path']).read_bytes();tail=json.loads(raw.splitlines()[-1]);receipt=Path(tail['receipt'])
p['previous_registry_sha256']=digest(raw);p['previous_registry_event']=tail
precheck(p)
cpu=[int(t.read_text())for d in Path('/sys/class/hwmon').glob('hwmon*')if(d/'name').exists()and(d/'name').read_text().strip()=='k10temp'for t in d.glob('temp*_input')]
print(json.dumps(dict(boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),registry_sha256=digest(raw),tail=tail,strong_sha256=sha_file(receipt.parent/'strong-closure.json'),release_sha256=sha_file(receipt),kfd=kfd(),model_stat=stat(p['model_path']),memory_available_kib=next(int(x.split()[1])for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')),disk_free_bytes=shutil.disk_usage(receipt.parent).free,CPU_mC=cpu,numpy_version=np.__version__,installed_files={x['path']:sha_file(x['path'])for x in p['installed_files']})))
'''
    command = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
               '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157', 'python3 -B -']
    result = subprocess.run(command, input=code, text=True, capture_output=True, timeout=45)
    with (H / 'freeze-lookup.json').open('x') as stream:
        json.dump(dict(actual_exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr), stream, indent=2)
    assert result.returncode == 0, result.stderr
    live = json.loads(result.stdout)
    accept_live(plan, prior, verified, live)
    with (H / 'freeze-live.json').open('x') as stream:
        json.dump(live, stream, indent=2); stream.write('\n')
    plan.pop('predecessor_pending'); plan.pop('predecessor_pending_plan_sha256')
    plan.update(method_only_draft=False, previous_registry_event=live['tail'], previous_registry_sha256=live['registry_sha256'],
        method_checks_sha256=sha(H / 'method-checks.json'),
        predecessor=dict(label=prior['label'], plan_sha256=sha(P / 'window-plan.json'), strong_sha256=verified['strong_sha256'],
            release_sha256=verified['release_sha256'], workload_passed=verified['passed'], actual_exit_code=0,
            independent_retirement_verified=True), source_has_frozen_uncommitted_qualification_updates=True,
        reader_verification_sha256=sha(H/'reader-verification.json'),
        live_state_verified_for_new_scope=True, analysis_source_sha256={str(p.relative_to(R)): sha(p) for p in H.glob('*.py')})
    spec = importlib.util.spec_from_file_location('output_scope', H / 'window-runner.py')
    runner = importlib.util.module_from_spec(spec); spec.loader.exec_module(runner)
    runner.validate_scope(plan, H / 'not-created')
    raw = (json.dumps(plan, sort_keys=True, indent=2) + '\n').encode()
    with (H / 'window-plan.json').open('xb') as stream:
        stream.write(raw)
    digest = hashlib.sha256(raw).hexdigest()
    (H / 'window-plan.sha256').write_text(digest + '\n')
    print(json.dumps(dict(label=plan['label'], plan_sha256=digest, GPU_started=False, predecessor_release_verified=True, cases=plan['cases'])))


if __name__ == '__main__':
    main()
