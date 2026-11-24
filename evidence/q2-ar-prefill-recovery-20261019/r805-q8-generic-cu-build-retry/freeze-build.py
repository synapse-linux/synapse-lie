# SPDX-License-Identifier: MIT
"""Freeze the strict-standard retry against the collected failed Q8 attempt."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
PREVIOUS = H.parent / 'r801-q8-generic-cu-build-method'
PACKAGE = H / 'package'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def previous_closure():
    p = read(PREVIOUS / 'masked-build-plan.json')
    want = sha(PREVIOUS / 'masked-build-plan.json')
    assert want == (PREVIOUS / 'masked-build-plan.sha256').read_text().strip()
    verified = read(PREVIOUS / 'verification.json')
    assert verified['full_build_outputs_collected'] and verified['external_passed']
    root = PREVIOUS / p['label']
    assert sha(root / 'plan.json') == want
    strong, release = read(root / 'strong-closure.json'), read(root / 'release.json')
    assert sha(root / 'strong-closure.json') == verified['strong_sha256'] == release['strong_closure_sha256']
    assert sha(root / 'release.json') == verified['release_sha256']
    assert strong['plan_sha256'] == release['plan_sha256'] == want
    assert strong['label'] == p['label'] and release['future_grant'] is False
    # Preserve the actual failed pre-compilation command; never relabel it PASS.
    assert verified['passed'] is False and strong['passed'] is False and release['passed'] is False
    assert read(root / 'build-case-result.json')['actual_exit_code'] == 1
    driver = read(PREVIOUS / 'actual-masked-build-driver-result.json')
    assert driver['actual_child_exit_code'] == 1 and driver['error'] is None and driver['timeout'] is False
    assert len(strong['artifact_hashes']) == verified['artifact_hashes_verified']
    actual = {str(f.relative_to(root)) for f in root.rglob('*') if f.is_file()}
    assert actual == set(strong['artifact_hashes']) | {'strong-closure.json', 'release.json'}
    for name, digest in strong['artifact_hashes'].items():
        path = root / name
        assert not path.is_symlink() and path.resolve().is_relative_to(root.resolve()) and sha(path) == digest, name
    external = read(PREVIOUS / 'external-check.json')
    assert read(PREVIOUS / 'external-check-exit.json')['actual_exit_code'] == 0
    assert external['passed'] and external['boot_matches'] and external['receipts_match'] and external['model_metadata_unchanged']
    assert external['release_sha256'] == verified['release_sha256'] and len(external['scans']) == 2
    groups = {str(row['process_group']) for row in strong['owned_identities']}
    for scan in external['scans']:
        assert set(scan['groups']) == groups and not scan['kfd'] and not scan['owned_pids'] and not any(scan['groups'].values())
    tail = external['registry_tail']
    assert tail['event'] == 'window_release' and tail['label'] == p['label'] and tail['future_grant'] is False
    assert tail['receipt_sha256'] == verified['release_sha256'] and tail['strong_closure_sha256'] == verified['strong_sha256']
    assert tail['boot_id'] == p['boot_id'] and tail['receipt'].endswith('/' + p['label'] + '/release.json')
    return p, verified, tail, read(root / 'admission.json')


def main():
    assert not (H / 'masked-build-plan.json').exists(), 'No implicit refreeze'
    old, verified, tail, admission = previous_closure()
    prep = read(H / 'preparation.json')
    assert prep['passed'] and prep['compile_guard_unchanged'] and prep['numerical_source_and_native_objects_unchanged']
    for name, pin in prep['unchanged_method_sources'].items():
        assert sha(H / name) == pin == sha(PREVIOUS / name), name
    controls = read(H / 'masked-build-method-checks.json')
    assert controls['passed'] and controls['refused_mutations'] == 48 and controls['exact_reused_lifecycle_helpers'] == 18
    for name, pin in controls['source_sha256'].items():
        assert sha(H / name) == pin, name
    assert read(H / 'local-checks.json')['passed']
    export = read(PACKAGE / 'workspace-export.json')
    assert sha(PACKAGE / 'workspace.tar.gz') == export['archive_sha256']
    assert sha(PACKAGE / 'workspace-inputs.json') == export['manifest_sha256']
    for name, pin in read(PACKAGE / 'workspace-inputs.json').items():
        if name.startswith(('tools/', 'src/', 'include/', 'kernels/', 'third_party/')) or name == 'LICENSE':
            assert sha(ROOT / name) == pin['sha256'], name
    keeper = load('retry_build_controller', H / 'build-controller.py')
    probe = dict(read(H / 'validation-fixture.json'), previous_registry_event=tail)
    source = keeper.HELPER_SOURCE + '\np=' + repr(probe) + '\nadmission=' + repr(admission) + '\n' + r'''
registry=Path(p['registry_path']).read_bytes()
assert json.loads(registry.splitlines()[-1])==p['previous_registry_event'],'Registry predecessor changed'
p['previous_registry_sha256']=digest(registry)
before=precheck(p)
path=Path('/proc',str(admission['supervisor_pid']),'stat')
if path.exists():
 fields=path.read_text().rsplit(') ',1)[1].split()
 assert fields[0]in ('Z','X')or int(fields[19])!=admission['supervisor_start_ticks'],'Prior keeper remains live'
assert shutil.disk_usage(Path(p['registry_path']).parents[3]).free>=p['min_disk_free_bytes']
for row in p['installed_files']:
 path=Path(row['path'])
 assert dict(path=row['path'],bytes=path.stat().st_size,sha256=sha_file(path))==row,'Installed tool changed'
precheck(p,before)
print(json.dumps(dict(passed=True,previous_registry_sha256=digest(before),previous_registry_event=p['previous_registry_event'],
 CPU_mc=thermal(p['cpu_limit_mc']),remote_stage=False,new_GPU_work=False)))
'''
    result = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
        '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
        'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -'],
        input=source.encode(), capture_output=True, timeout=55)
    for name, raw in [('preflight.stdout', result.stdout), ('preflight.stderr', result.stderr)]:
        with (H / name).open('xb') as stream:
            stream.write(raw)
    with (H / 'preflight-exit.json').open('x') as stream:
        json.dump(dict(actual_exit_code=result.returncode, remote_stage=False, new_GPU_work=False), stream)
    assert result.returncode == 0, result.stderr.decode(errors='replace')
    live = json.loads(result.stdout)
    assert live['passed'] and live['previous_registry_event'] == tail
    inputs = {name: str((PACKAGE / name if name.startswith('workspace') else H / name).relative_to(ROOT)) for name in sorted(keeper.STAGED)}
    plan = dict(probe, local_inputs=inputs, previous_registry_sha256=live['previous_registry_sha256'],
        staged_sha256={name: sha(ROOT / path) for name, path in inputs.items()},
        staged_sizes={name: (ROOT / path).stat().st_size for name, path in inputs.items()},
        runner_source_sha256=sha(H / 'build-controller.py'), local_source_inventory_sha256=sha(PACKAGE / 'workspace-inputs.json'),
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        predecessor=dict(label=old['label'], plan_sha256=sha(PREVIOUS / 'masked-build-plan.json'),
            strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'],
            original_operational_passed=False, failure_preserved=True, external_retirement_passed=True),
        authorization='Standing user authorization for .157 optimization tests and necessary builds. Strict C++20 HIP retry only; numerical source/native control/compile guard unchanged. Five FDs and ports owner-waived. GPU-masked build,16 host CTests,independent review,strong owned closure,release and external verification. No model/GPU execution,model payload hash,installation,tuning,foreign cleanup,deployment or future grant.')
    plan.pop('test_fixture_only_not_admission', None)
    keeper.validate(plan)
    with (H / 'masked-build-plan.json').open('x') as stream:
        json.dump(plan, stream, sort_keys=True, indent=2)
        stream.write('\n')
    (H / 'masked-build-plan.sha256').write_text(sha(H / 'masked-build-plan.json') + '\n')
    names = ['masked-build-plan.json', 'masked-build-plan.sha256', 'build-controller.py', 'owned-build-helpers.py',
        'build-case.py', 'build-review.py', 'launch-build.py', 'drive-build.py', 'external-build-check.py',
        'collect-build.py', 'safe-extraction.py']
    (H / 'launcher-inputs.json').write_text(json.dumps({name: sha(H / name) for name in names}, indent=2) + '\n')
    print(json.dumps(dict(passed=True, plan_sha256=sha(H / 'masked-build-plan.json'), GPU_admitted=False, future_grant=False)))


if __name__ == '__main__':
    main()
