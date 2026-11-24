# SPDX-License-Identifier: MIT
"""Freeze two Q8 delivery profiles after the actual shared-model link retirement."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import subprocess

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
BUILD = H.parent / 'r868-q8-weight-hint-symmetric-build'


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    assert not (H / 'window-plan.json').exists(), 'No implicit refreeze'
    plan = read(H / 'method-draft.json')
    controls = read(H / 'method-checks.json')
    assert controls['passed'] and controls['CPU_only'] and not controls['GPU_used']
    assert controls['plan_sha256'] == sha(H / 'method-draft.json')
    assert len(controls['unchanged_owned_helpers']) >= 20 and controls['owned_main_control_flow_unchanged_exactly']
    assert controls['actual_nonzero_child_exit_preserved'] and controls['remote_masked_preflight_required']
    assert not controls['local_HIP_preflight_executed']
    assert read(H / 'method-final-thermal/result.json')['exit_code'] == 0
    for name, pin in controls['source_sha256'].items():
        assert sha(H / name) == pin, name
    for name, path in plan['local_inputs'].items():
        assert sha(ROOT / path) == plan['staged_sha256'][name]
        assert (ROOT / path).stat().st_size == plan['staged_sizes'][name]
    for name, pin in plan['source_sha256'].items():
        assert sha(ROOT / name) == pin
    assert shutil.disk_usage(H).free >= 2 * plan['archive_limits']['total_collected_bytes'] + 64 * 1024**2
    binding = read(BUILD / 'route-method/actual-build-binding.json')
    assert sha(BUILD / 'route-method/actual-build-binding.json') == plan['symmetric_host_binding_sha256']
    spec = importlib.util.spec_from_file_location('actual_symmetric_binding', BUILD / 'route-method/bind-build.py')
    current = importlib.util.module_from_spec(spec);spec.loader.exec_module(current)
    assert current.intake() == binding
    prior = read(BUILD / 'masked-build-plan.json')
    verified = read(BUILD / 'verification.json')
    external = read(BUILD / 'external-check.json')
    driver = read(BUILD / 'actual-masked-build-driver-result.json')
    assert verified['passed'] and verified['external_passed'] and external['passed']
    assert driver['actual_child_exit_code'] == 0 and not driver['timeout'] and driver['error'] is None
    root = BUILD / prior['label']
    strong, release = read(root / 'strong-closure.json'), read(root / 'release.json')
    assert strong['passed'] and release['passed'] and release['future_grant'] is False
    assert strong['plan_sha256'] == release['plan_sha256'] == sha(BUILD / 'masked-build-plan.json') == sha(root / 'plan.json')
    assert sha(root / 'strong-closure.json') == verified['strong_sha256'] == release['strong_closure_sha256']
    assert sha(root / 'release.json') == verified['release_sha256'] == external['release_sha256']
    assert external['boot_matches'] and external['receipts_match'] and external['model_metadata_unchanged']
    groups = {str(row['process_group']) for row in strong['owned_identities']}
    assert len(external['scans']) == 2
    for scan in external['scans']:
        assert set(scan['groups']) == groups and not scan['owned_pids'] and not scan['kfd'] and not any(scan['groups'].values())
    assert len(strong['artifact_hashes']) == verified['artifact_hashes_verified'] == binding['artifact_hashes_verified']
    for name, pin in strong['artifact_hashes'].items():
        assert sha(root / name) == pin, name
    proof = read(root / 'workspace/build/build-receipt.json')
    assert proof['passed'] and proof['actual_CTests'] == 31 and proof['model_numerical_HIP_units_compiled'] == 0 and proof['actual_C17_units'] == 10 and proof['actual_host_only_HIP_units'] == 2 and not proof['GPU_used'] and proof['executor_and_all_parent_archives_unchanged']
    assert sha(root / 'workspace/build/build-receipt.json') == plan['build_proof_sha256']
    assert proof['binaries']['captured']['sha256'] == plan['staged_sha256']['fixture-model']
    tail = external['registry_tail']
    assert tail['event'] == 'window_release' and tail['label'] == prior['label']
    assert tail['receipt_sha256'] == verified['release_sha256'] and tail['strong_closure_sha256'] == verified['strong_sha256']
    plan.update(previous_registry_event=tail)
    keeper_source = (H / 'window-runner.py').read_text().split("if __name__ == '__main__':")[0]
    source = keeper_source + '\nimport shutil\nsignal.alarm(40)\np=' + repr(plan) + '\n' + r'''
raw=Path(p['registry_path']).read_bytes()
assert json.loads(raw.splitlines()[-1])==p['previous_registry_event'],'Registry predecessor changed'
p['previous_registry_sha256']=digest(raw)
before=precheck(p)
assert not (Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']).exists()
assert shutil.disk_usage(Path(p['registry_path']).parents[3]).free>=p['min_disk_free_bytes']
for row in p['installed_files']:
 path=Path(row['path'])
 assert sha_file(path)==row['sha256'] and ('bytes'not in row or path.stat().st_size==row['bytes']),'Installed tool changed'
precheck(p,before)
cache={}
for f in sorted(Path(p['normal_cache']['root']).rglob('*')):
 if f.is_file():cache[str(f.relative_to(p['normal_cache']['root']))]=stat(f)
print(json.dumps(dict(passed=True,tail=p['previous_registry_event'],registry_sha256=digest(before),
 sensors=thermal(p['cpu_limit_mc']),cache_inventory=cache,GPU_started=False,remote_stage=False)))
'''
    result = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
        '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157', 'python3 -B -'],
        input=source.encode(), capture_output=True, timeout=55)
    with (H / 'freeze-lookup.json').open('x') as stream:
        json.dump(dict(actual_exit_code=result.returncode, stdout=result.stdout.decode(errors='replace'),
                       stderr=result.stderr.decode(errors='replace')), stream, indent=2)
        stream.write('\n')
    assert result.returncode == 0, result.stderr.decode(errors='replace')
    live = json.loads(result.stdout)
    assert live['passed'] and live['tail'] == tail
    assert live['cache_inventory']==plan['normal_cache']['inventory_before'],'Persistent cache inventory changed;reassess scope before stage'
    plan.pop('predecessor_pending')
    plan.update(method_only_draft=False, previous_registry_event=tail,
        previous_registry_sha256=live['registry_sha256'],
        predecessor=dict(label=prior['label'], plan_sha256=sha(BUILD / 'masked-build-plan.json'),
            strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'],
            workload_passed=True, independent_retirement_verified=True),
        method_checks_sha256=sha(H / 'method-checks.json'),
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        analysis_source_sha256={str(path.relative_to(ROOT)): sha(path) for path in H.glob('*.py')})
    spec = importlib.util.spec_from_file_location('current_operator_keeper', H / 'window-runner.py')
    keeper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(keeper)
    keeper.validate_scope(plan, H / 'not-created')
    with (H / 'window-plan.json').open('x') as stream:
        json.dump(plan, stream, sort_keys=True, indent=2)
        stream.write('\n')
    (H / 'window-plan.sha256').write_text(sha(H / 'window-plan.json') + '\n')
    (H / 'freeze-live.json').write_text(json.dumps(live, indent=2) + '\n')
    print(json.dumps(dict(passed=True, GPU_started=False, plan_sha256=sha(H / 'window-plan.json'),
                          predecessor=prior['label'])))


if __name__ == '__main__':
    main()
