# SPDX-License-Identifier: MIT
"""Freeze one normal-artifact model comparison against the closed R757 build."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
P = H.parent / 'r821-q8-compatible-model-build'
read = lambda p: json.loads(Path(p).read_bytes())


def sha(path):
    with Path(path).open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def local_ready():
    p, checks = read(H / 'method-draft.json'), read(H / 'method-checks.json')
    thermal = read(H / 'method-thermal/result.json')
    assert checks['passed'] and checks['CPU_only'] and not checks['GPU_used']
    assert not checks['local_HIP_preflight_executed'] and checks['remote_masked_preflight_required']
    assert checks['plan_sha256'] == sha(H / 'method-draft.json')
    assert len(checks['negative_controls']) >= 203 and len(checks['unchanged_owned_helpers']) == 24
    assert checks['owned_helpers_and_main_flow_preserved'] and checks['actual_nonzero_child_exit_preserved']
    assert checks['complete_archive_roundtrip'] and checks['all_declared_frontiers_and_complete_output_arrays_exercised']
    assert thermal['exit_code'] == thermal['child_exit_code'] == 0 and thermal['reason'] is None
    for name, digest in checks['source_sha256'].items(): assert sha(H / name) == digest, name
    for key, name in [('runner_source_sha256', 'window-runner.py'), ('launcher_sha256', 'launch-window.py'),
            ('local_driver_sha256', 'drive-window.py'), ('external_checker_sha256', 'external-check.py')]:
        assert p[key] == sha(H / name)
    for name, path in p['local_inputs'].items():
        assert sha(R / path) == p['staged_sha256'][name], name
        assert (R / path).stat().st_size == p['staged_sizes'][name], name
    for name, digest in p['source_sha256'].items(): assert sha(R / name) == digest, name
    assert sha(R / p['base_preparation_receipt']) == p['build_receipt_sha256']
    assert p['predecessor_pending_plan_sha256'] == sha(P / 'masked-build-plan.json')
    tree = ast.parse((H / 'external-check.py').read_text())
    values = {n.targets[0].id: n.value for n in tree.body if isinstance(n, ast.Assign)
        and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name)}
    for name, expected in [('base', '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + p['label']),
            ('registry', p['registry_path'])]:
        value = values[name]
        assert isinstance(value, ast.Call) and isinstance(value.func, ast.Name) and value.func.id == 'Path'
        assert len(value.args) == 1 and ast.literal_eval(value.args[0]) == expected
    return p


def closed_predecessor(p):
    prior, verified, external = read(P / 'masked-build-plan.json'), read(P / 'verification.json'), read(P / 'external-check.json')
    root = P / prior['label']
    strong, release, review = read(root / 'strong-closure.json'), read(root / 'release.json'), read(root / 'independent-review.json')
    driver = read(P / 'actual-masked-build-driver-result.json')
    assert verified['passed'] and verified['external_passed'] and external['passed'] and review['passed']
    assert review['actual_CTests'] == 13 and driver['actual_child_exit_code'] == 0
    assert not driver['timeout'] and driver['error'] is None
    assert strong['passed'] and release['passed'] and not release['future_grant']
    assert sha(root / 'strong-closure.json') == verified['strong_sha256'] == release['strong_closure_sha256']
    assert sha(root / 'release.json') == verified['release_sha256'] == external['release_sha256']
    assert strong['plan_sha256'] == release['plan_sha256'] == sha(P / 'masked-build-plan.json')
    assert strong['commands'] == [dict(role='build', actual_exit_code=0), dict(role='review', actual_exit_code=0)]
    assert len(external['scans']) == 2
    assert all(not s['owned_pids'] and not s['kfd'] and not any(s['groups'].values()) for s in external['scans'])
    assert len(strong['artifact_hashes']) == verified['artifact_hashes_verified'] == 7735
    for name, digest in strong['artifact_hashes'].items(): assert sha(root / name) == digest, name
    assert p['predecessor_pending'] == prior['label']
    assert all(strong['artifact_hashes'][name] == digest for name, digest in p['predecessor_artifact_hashes'].items())
    return prior, verified


def accept_live(p, prior, verified, live):
    assert live['boot_id'] == p['boot_id'] and not live['kfd']
    tail = live['tail']
    assert tail['boot_id'] == p['boot_id'] and tail['event'] == 'window_release' and tail['label'] == prior['label']
    assert live['strong_sha256'] == verified['strong_sha256'] == tail['strong_closure_sha256']
    assert live['release_sha256'] == verified['release_sha256'] == tail['receipt_sha256']
    assert tail['receipt'] == '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + prior['label'] + '/release.json'
    assert tail['future_grant'] is False
    assert live['model_stat'] == p['model_assets']['qwen']['stat']
    assert live['memory_available_kib'] >= p['min_memory_available_kib']
    assert live['disk_free_bytes'] >= p['min_disk_free_bytes']
    assert live['CPU_mC'] and all(type(t) is int and -20000 < t <= p['cpu_limit_mc'] for t in live['CPU_mC'])
    assert live['profiler_sha256'] == p['profiler_sha256']
    assert live['installed_files'] == {x['path']: x['sha256'] for x in p['installed_files']}
    assert live['storage'] == p['expected_source_storage']
    assert live['predecessor_artifacts'] == p['predecessor_artifact_hashes']
    assert type(live['registry_sha256']) is str and len(live['registry_sha256']) == 64
    assert all(c in '0123456789abcdef' for c in live['registry_sha256'])


def main():
    assert not (H / 'window-plan.json').exists()
    p = local_ready()
    assert read(H / 'freeze-checks.json')['passed']
    prior, verified = closed_predecessor(p)
    source = (H / 'window-runner.py').read_text().split("if __name__ == '__main__':")[0]
    code = source + '\nsignal.alarm(40)\np=' + repr(p) + """
raw=Path(p['registry_path']).read_bytes();tail=json.loads(raw.splitlines()[-1]);receipt=Path(tail['receipt'])
p['previous_registry_sha256']=digest(raw);p['previous_registry_event']=tail
precheck(p)
cpu=[int(t.read_text()) for d in Path('/sys/class/hwmon').glob('hwmon*') if (d/'name').exists() and (d/'name').read_text().strip()=='k10temp' for t in d.glob('temp*_input')]
live=dict(boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),registry_sha256=digest(raw),tail=tail,strong_sha256=sha_file(receipt.parent/'strong-closure.json'),release_sha256=sha_file(receipt),kfd=kfd(),model_stat=stat(p['model_path']),memory_available_kib=next(int(x.split()[1])for x in Path('/proc/meminfo').read_text().splitlines()if x.startswith('MemAvailable:')),disk_free_bytes=shutil.disk_usage(receipt.parent).free,CPU_mC=cpu,profiler_sha256=sha_file(p['profiler_path']),installed_files={x['path']:sha_file(x['path'])for x in p['installed_files']},storage=inspect(p),predecessor_artifacts={name:sha_file(receipt.parent/name)for name in p['predecessor_artifact_hashes']})
assert raw==Path(p['registry_path']).read_bytes() and not kfd()
print(json.dumps(live))
"""
    result = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
        '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157', 'python3 -B -'],
        input=code, text=True, capture_output=True, timeout=60)
    attempt = len(list(H.glob('freeze-lookup-attempt-*.json'))) + 1
    path = H / ('freeze-lookup-attempt-' + str(attempt) + '.json')
    path.write_text(json.dumps(dict(actual_exit_code=result.returncode, stdout=result.stdout, stderr=result.stderr), indent=2) + '\n')
    assert result.returncode == 0, result.stderr
    live = json.loads(result.stdout)
    accept_live(p, prior, verified, live)
    (H / 'freeze-live.json').write_text(json.dumps(live, indent=2) + '\n')
    p.pop('predecessor_pending')
    p.pop('predecessor_pending_plan_sha256')
    p.update(method_only_draft=False, previous_registry_event=live['tail'], previous_registry_sha256=live['registry_sha256'],
        method_checks_sha256=sha(H / 'method-checks.json'),
        predecessor=dict(label=prior['label'], plan_sha256=sha(P / 'masked-build-plan.json'),
            strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'],
            workload_passed=True, actual_exit_code=0, independent_retirement_verified=True),
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
        source_has_frozen_uncommitted_qualification_updates=True,
        analysis_source_sha256={str(f.relative_to(R)): sha(f) for f in H.glob('*.py')})
    spec = importlib.util.spec_from_file_location('normal_Q8_keeper', H / 'window-runner.py')
    keeper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(keeper)
    keeper.validate_scope(p, H / 'not-created')
    raw = (json.dumps(p, sort_keys=True, indent=2) + '\n').encode()
    assert 0 < len(raw) <= 1048576
    with (H / 'window-plan.json').open('xb') as out: out.write(raw)
    (H / 'window-plan.sha256').write_text(hashlib.sha256(raw).hexdigest() + '\n')
    print(json.dumps(dict(passed=True, plan_sha256=hashlib.sha256(raw).hexdigest(), GPU_started=False,
        cases=p['cases'], stage_bytes=sum(p['staged_sizes'].values()), whole_seconds=p['whole_seconds'])))


if __name__ == '__main__':
    main()
