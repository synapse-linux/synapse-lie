# SPDX-License-Identifier: MIT
"""Freeze one masked Q2 build against the preserved R808 host-flag failure release and live gates."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
P = H.parent / 'r808-q2-feature64-build-retry'


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def main():
    assert not (H / 'masked-build-plan.json').exists(), 'No implicit refreeze'
    spec = importlib.util.spec_from_file_location('Q2_build_controller', H / 'build-controller.py')
    keeper = importlib.util.module_from_spec(spec);spec.loader.exec_module(keeper)
    old, verified, external = read(P / 'masked-build-plan.json'), read(P / 'verification.json'), read(P / 'external-check.json')
    root = P / old['label']
    assert verified['passed'] is False and verified['external_passed'] and external['passed']
    strong, release = read(root / 'strong-closure.json'), read(root / 'release.json')
    assert sha(root / 'plan.json') == sha(P / 'masked-build-plan.json') == strong['plan_sha256'] == release['plan_sha256']
    assert sha(root / 'strong-closure.json') == verified['strong_sha256'] == release['strong_closure_sha256']
    assert sha(root / 'release.json') == verified['release_sha256'] == external['release_sha256']
    assert strong['passed'] is False and release['passed'] is False and release['future_grant'] is False
    assert read(root/'build-case-result.json')['actual_exit_code']==1
    assert read(P/'actual-masked-build-driver-result.json')['actual_child_exit_code']==1
    assert len(strong['artifact_hashes']) == verified['artifact_hashes_verified'] == 1035
    assert {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()} == set(strong['artifact_hashes']) | {'strong-closure.json', 'release.json'}
    for name, digest in strong['artifact_hashes'].items():
        p = root / name
        assert not p.is_symlink() and p.resolve().is_relative_to(root.resolve()) and sha(p) == digest
    assert read(P / 'external-check-exit.json')['actual_exit_code'] == 0
    assert external['boot_matches'] and external['model_metadata_unchanged'] and external['receipts_match']
    assert len(external['scans']) == 2
    for scan in external['scans']:
        assert not scan['kfd'] and not scan['owned_pids'] and not any(scan['groups'].values())
    tail = external['registry_tail']
    assert tail['event'] == 'window_release' and tail['label'] == old['label'] and tail['receipt_sha256'] == verified['release_sha256']
    fixture = read(H / 'validation-fixture.json')
    fixture['previous_registry_event'] = tail
    fixture['boot_id'], fixture['registry_path'], fixture['model_assets'] = old['boot_id'], old['registry_path'], old['model_assets']
    checks = read(H / 'masked-build-method-checks.json')
    assert checks['passed'] and checks['refused_mutations'] == 48 and checks['exact_reused_lifecycle_helpers'] == 18
    for name, digest in checks['source_sha256'].items():
        assert sha(H / name) == digest
    for name in ['contracts', 'method', 'package-validation']:
        result = read(H / (name + '-thermal/result.json'))
        assert result['child_exit_code'] == result['exit_code'] == 0
    inputs = read(H / 'package/workspace-inputs.json')
    for name, pin in inputs.items():
        if name.startswith(('tools/', 'src/', 'include/', 'kernels/', 'third_party/')) or name == 'LICENSE':
            assert sha(ROOT / name) == pin['sha256'], name
    admission = read(root / 'admission.json')
    source = keeper.HELPER_SOURCE + '\np=' + repr(fixture) + '\nadmission=' + repr(admission) + '\n' + r'''
raw=Path(p['registry_path']).read_bytes()
assert json.loads(raw.splitlines()[-1])==p['previous_registry_event'],'Registry predecessor changed'
p['previous_registry_sha256']=digest(raw)
before=precheck(p)
proc=Path('/proc',str(admission['supervisor_pid']),'stat')
if proc.exists():
 fields=proc.read_text().rsplit(') ',1)[1].split()
 assert fields[0]in ('Z','X')or int(fields[19])!=admission['supervisor_start_ticks'],'Previous keeper still live'
assert shutil.disk_usage(Path(p['registry_path']).parents[3]).free>=p['min_disk_free_bytes']
for row in p['installed_files']:
 path=Path(row['path'])
 assert path.stat().st_size==row['bytes']and sha_file(path)==row['sha256'],'SDK changed: '+str(path)
precheck(p,before)
print(json.dumps(dict(passed=True,previous_registry_sha256=digest(before),previous_registry_event=p['previous_registry_event'],CPU_mc=thermal(p['cpu_limit_mc']),remote_stage=False,new_GPU_work=False)))
'''
    child = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
        '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
        'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -'],
        input=source.encode(), capture_output=True, timeout=55)
    for name, raw in [('preflight.stdout', child.stdout), ('preflight.stderr', child.stderr)]:
        with (H / name).open('xb') as stream:stream.write(raw)
    (H / 'preflight-exit.json').write_text(json.dumps(dict(actual_exit_code=child.returncode)) + '\n')
    assert child.returncode == 0, child.stderr.decode(errors='replace')
    live = json.loads(child.stdout)
    assert live['passed']
    plan = dict(fixture, previous_registry_sha256=live['previous_registry_sha256'],
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        source_has_frozen_uncommitted_qualification_updates=True,
        predecessor=dict(label=old['label'], plan_sha256=sha(P / 'masked-build-plan.json'),
                         strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256']),
        authorization='Standing owner authorization for .157 optimization tests and necessary masked HIP builds; five FDs/ports owner-waived. Host-only completion reusing both R808 HIP objects and eight passed CTests. Zero HIP/numerical recompilation; fix only CMake forced-header grouping and build three host objects/client; import exact selected control, independent static review,strong closure,release,external scans. No GPU/model forward,model payload hash,installation,tuning,foreign cleanup,deployment or future grant.')
    plan.pop('test_fixture_only_not_admission')
    for name in keeper.STAGED:
        path = ROOT / plan['local_inputs'][name]
        assert sha(path) == plan['staged_sha256'][name] and path.stat().st_size == plan['staged_sizes'][name]
    keeper.validate(plan)
    with (H / 'masked-build-plan.json').open('x') as stream:
        json.dump(plan, stream, indent=2, sort_keys=True);stream.write('\n')
    (H / 'masked-build-plan.sha256').write_text(sha(H / 'masked-build-plan.json') + '\n')
    names = ['masked-build-plan.json','masked-build-plan.sha256','build-controller.py','owned-build-helpers.py',
             'build-case.py','build-review.py','launch-build.py','drive-build.py','external-build-check.py',
             'collect-build.py','safe-extraction.py']
    (H / 'launcher-inputs.json').write_text(json.dumps({name:sha(H/name) for name in names},indent=2)+'\n')
    print(json.dumps(dict(passed=True,plan_sha256=sha(H/'masked-build-plan.json'),GPU_admitted=False,future_grant=False)))


if __name__ == '__main__':
    main()
