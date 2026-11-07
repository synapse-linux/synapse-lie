# SPDX-License-Identifier: MIT
"""Freeze the matched Q8 host link only after collected Mini retirement."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
MINI = R / 'evidence/halo-q2-mini-nothink-mtp-20261107-r867'
read = lambda p: json.loads(Path(p).read_bytes())


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def bindings(plan, verified, strong, release, external, external_exit):
    """Retirement integrity is separate from the original workload verdict."""
    assert verified['passed'] is True and verified['inventory_verified'] is True
    assert verified['external_passed'] is True and external['passed'] is True
    assert external_exit['actual_exit_code'] == 0
    assert strong['plan_sha256'] == release['plan_sha256'] == verified['plan_sha256']
    assert strong['label'] == release['label'] == plan['label']
    assert release['future_grant'] is False and strong['future_grant'] is False
    assert strong['passed'] == release['passed'] == verified['original_operational_passed']
    assert verified['artifact_hashes_verified'] == len(strong['artifact_hashes'])
    assert release['strong_closure_sha256'] == verified['strong_sha256']
    assert external['release_sha256'] == verified['release_sha256']
    assert external['model_metadata_unchanged'] is True
    assert external['container_query_exit'] == 0
    assert external['owned_containers_remaining'] == []
    groups = {str(row['process_group']) for row in strong['owned_identities']}
    assert groups and len(external['scans']) == len(strong['scans']) == 2
    for scan in external['scans']:
        assert set(scan['groups']) == groups
        assert not scan['owned_pids'] and not scan['kfd'] and not any(scan['groups'].values())
    for scan in strong['scans']:
        assert set(scan['groups']) == groups
        assert not scan['kfd'] and not any(scan['groups'].values())
    tail = external['registry_tail']
    assert tail['event'] == 'window_release' and tail['label'] == plan['label']
    assert tail['future_grant'] is False and tail['boot_id'] == plan['boot_id']
    assert tail['receipt_sha256'] == verified['release_sha256']
    assert tail['strong_closure_sha256'] == verified['strong_sha256']
    return dict(passed=True, original_operational_passed=strong['passed'],
                original_all_tasks_passed=verified['original_all_tasks_passed'],
                original_reward_one=verified['original_reward_one'],
                quality_verdict_unchanged=True, registry_tail=tail)


def verify_retirement(directory, required_label, required_plan_sha256):
    directory = Path(directory)
    plan = read(directory / 'window-plan.json')
    assert plan['label'] == required_label
    assert sha(directory / 'window-plan.json') == required_plan_sha256
    # A missing receipt is not permission to infer completion from elapsed time.
    verified = read(directory / 'collection-verification.json')
    root = directory / required_label
    strong = read(root / 'strong-closure.json')
    release = read(root / 'release.json')
    external = read(root / 'external-check.json')
    code = read(root / 'external-check-exit.json')
    result = bindings(plan, verified, strong, release, external, code)
    assert sha(root / 'plan.json') == verified['plan_sha256'] == required_plan_sha256
    assert sha(root / 'strong-closure.json') == verified['strong_sha256']
    assert sha(root / 'release.json') == verified['release_sha256']
    for name, pin in strong['artifact_hashes'].items():
        path = root / name
        if name == 'synapse-lie-server' and not path.exists():
            path = R / plan['local_inputs'][name]
        assert path.is_file() and not path.is_symlink() and sha(path) == pin, name
    return dict(result, verified=verified, plan=plan, root=root,
                admission=read(root / 'admission.json'))


def main():
    assert not (H / 'masked-build-plan.json').exists(), 'No implicit refreeze'
    plan = read(H / 'validation-fixture.json')
    prior = verify_retirement(MINI, plan['required_prior_window_label'],
                              plan['required_prior_window_plan_sha256'])
    controls = read(H / 'masked-build-method-checks.json')
    assert controls['passed'] and controls['refused_mutations'] == 48
    for name, pin in controls['source_sha256'].items():
        assert sha(H / name) == pin, name
    gate = read(H / 'freeze-gate-checks.json')
    assert gate['passed'] and gate['actual_network_calls'] == 0
    assert gate['actual_R867_uncollected_before_any_network']
    for name, pin in gate['source_sha256'].items():
        assert sha(H / name) == pin, name
    assert read(H / 'parent-owner-link-intake.json')['passed']
    assert read(H / 'parent-owner-thermal/result.json')['exit_code'] == 0
    package = read(H / 'package-verification.json')
    assert package['passed'] and package['predecessor_pending']
    assert sha(H / 'package/workspace.tar.gz') == package['archive_sha256']
    assert sha(H / 'package/workspace-inputs.json') == package['manifest_sha256']
    for name, pin in package['source_capsule_sha256'].items():
        path = H / name if name == 'build-model.py' else R / name
        assert sha(path) == pin, name
    spec = importlib.util.spec_from_file_location('qualified_keeper', H / 'build-controller.py')
    keeper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(keeper)
    plan['previous_registry_event'] = prior['registry_tail']
    source = keeper.HELPER_SOURCE + '\np=' + repr(plan) + '\na=' + repr(prior['admission']) + '\n' + r'''
raw=Path(p['registry_path']).read_bytes()
assert json.loads(raw.splitlines()[-1])==p['previous_registry_event'],'Registry predecessor changed'
p['previous_registry_sha256']=digest(raw)
before=precheck(p)
proc=Path('/proc',str(a['supervisor_pid']),'stat')
if proc.exists():
 fields=proc.read_text().rsplit(') ',1)[1].split()
 assert fields[0]in('Z','X')or int(fields[19])!=a['supervisor_start_ticks'],'Mini keeper still live'
for row in p['installed_files']:
 f=Path(row['path'])
 assert f.stat().st_size==row['bytes']and sha_file(f)==row['sha256'],str(f)
assert shutil.disk_usage(Path(p['registry_path']).parents[3]).free>=p['min_disk_free_bytes']
assert not (Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']).exists()
precheck(p,before)
print(json.dumps(dict(passed=True,registry_sha256=digest(before),remote_stage=False,GPU_used=False,temperatures=thermal(p['cpu_limit_mc']))))
'''
    command = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
        '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
        'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
    q = subprocess.run(command, input=source.encode(), capture_output=True, timeout=55)
    (H / 'preflight.stdout').write_bytes(q.stdout)
    (H / 'preflight.stderr').write_bytes(q.stderr)
    (H / 'preflight-exit.json').write_text(json.dumps(dict(actual_exit_code=q.returncode)) + '\n')
    assert q.returncode == 0, q.stderr.decode(errors='replace')
    live = json.loads(q.stdout)
    plan.update(previous_registry_sha256=live['registry_sha256'],
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
        predecessor=dict(label=prior['plan']['label'],
            plan_sha256=prior['verified']['plan_sha256'],
            strong_sha256=prior['verified']['strong_sha256'],
            release_sha256=prior['verified']['release_sha256'],
            original_operational_passed=prior['original_operational_passed'],
            original_all_tasks_passed=prior['original_all_tasks_passed']),
        authorization='Standing owner-authorized .157 optimization work,CPU100C,GLM off,owner-waived FDs/ports. '
            'After verified actual Mini R867 release only: GPU-masked matched host link of the symmetric '
            'C17 numerical-leaf Q8 wrapper over R790, preserving qualified HTTP fix525639a18 and all39 '
            'selected numerical images. Import the qualified hint object;no numerical/model executor '
            'compilation.31actual CTests,2host-only HIP units,three clients,independent review and '
            'strong closure/release/external scans. No model/GPU forward,installation,tuning,cleanup, '
            'deployment,default promotion or future grant.',
        freeze_inputs_sha256={n:sha(H/n) for n in ['freeze-build.py',
            'test-freeze-gates.py', 'freeze-gate-checks.json', 'parent-owner-link-intake.json']})
    plan.pop('test_fixture_only_not_admission')
    plan.pop('predecessor_pending')
    for name in keeper.STAGED:
        path = R / plan['local_inputs'][name]
        assert sha(path) == plan['staged_sha256'][name] and path.stat().st_size == plan['staged_sizes'][name]
    keeper.validate(plan)
    with (H / 'masked-build-plan.json').open('x') as output:
        json.dump(plan, output, sort_keys=True, indent=2)
        output.write('\n')
    (H / 'masked-build-plan.sha256').write_text(sha(H / 'masked-build-plan.json') + '\n')
    names = ['masked-build-plan.json', 'masked-build-plan.sha256', 'build-controller.py',
        'owned-build-helpers.py', 'build-case.py', 'build-review.py', 'launch-build.py',
        'drive-build.py', 'external-build-check.py', 'collect-build.py', 'safe-extraction.py']
    (H / 'launcher-inputs.json').write_text(json.dumps({n:sha(H/n) for n in names}, indent=2) + '\n')
    print(json.dumps(dict(passed=True, plan_sha256=sha(H / 'masked-build-plan.json'),
                         admitted=False, future_grant=False)))


if __name__ == '__main__':
    main()
