# SPDX-License-Identifier: MIT
"""Freeze the Q8 build only after collected, independently retired Mini FINE.

This performs a read-only final preflight; the separate launcher still owns
fresh live admission. Missing/active Mini closure is a refusal, never a grant.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
MINI = ROOT / 'evidence/halo-q2-mini-nothink-mtp-20261106-r792'
PACKAGE = H.parent / 'r800-q8-generic-cu-build-preparation/package-r2'
MINI_PLAN_SHA256 = '41b74f4c32f61faa198d8515d8e878ef199d64444eb69ff7038bb00b2ab823c3'


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def closed_predecessor(base, source_root):
    verified = base / 'collection-verification.json'
    require(verified.is_file(), 'Original Mini closure/collection is not yet complete; no new frozen window')
    verification = json.loads(verified.read_bytes())
    require(all(verification.get(k) is True for k in ['passed', 'inventory_verified', 'external_passed']),
            'Mini collection/external retirement is unverified')
    plan = json.loads((base / 'window-plan.json').read_bytes())
    require(sha(base / 'window-plan.json') == MINI_PLAN_SHA256 ==
            (base / 'window-plan.sha256').read_text().strip(), 'Unexpected original Mini plan')
    collected = base / plan['label']
    require(sha(base / 'window-plan.json') == verification['plan_sha256'] == sha(collected / 'plan.json'),
            'Mini plan identity differs')
    strong, release, external = [json.loads((collected / name).read_bytes()) for name in
                                 ['strong-closure.json', 'release.json', 'external-check.json']]
    meta = json.loads((base / 'collection-preflight.stdout').read_bytes())
    require(meta['passed'] is True and meta['external_sha256'] == sha(collected / 'external-check.json') and
            meta['strong_sha256'] == verification['strong_sha256'] and
            meta['release_sha256'] == verification['release_sha256'], 'Mini collection preflight identity differs')
    require(sha(collected / 'strong-closure.json') == verification['strong_sha256'] and
            sha(collected / 'release.json') == verification['release_sha256'] and
            release['strong_closure_sha256'] == verification['strong_sha256'] and
            strong['label'] == plan['label'] and strong['plan_sha256'] == release['plan_sha256'] == verification['plan_sha256'] and
            release['future_grant'] is False, 'Mini strong/release receipt differs')
    expected_groups = {str(row['process_group']) for row in strong['owned_identities']}
    require(external['passed'] is True and external['model_metadata_unchanged'] is True and
            external['release_sha256'] == verification['release_sha256'] and
            type(external['container_query_exit']) is int and external['container_query_exit'] == 0 and
            not external['owned_containers_remaining'] and
            len(external['scans']) == 2 and all(set(r['groups']) == expected_groups and
                                              not r['kfd'] and not r['owned_pids'] and not any(r['groups'].values())
                                              for r in external['scans']), 'Mini external closure is incomplete')
    tail = external['registry_tail']
    require(tail['event'] == 'window_release' and tail['label'] == plan['label'] and
            tail['boot_id'] == plan['boot_id'] and
            tail['receipt'] == '/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run/' + plan['label'] + '/release.json' and
            tail['future_grant'] is False and tail['receipt_sha256'] == verification['release_sha256'] and
            tail['strong_closure_sha256'] == verification['strong_sha256'], 'Mini external registry tail differs')
    artifacts = strong['artifact_hashes']
    require(type(artifacts) is dict and artifacts and len(artifacts) == verification['artifact_hashes_verified'],
            'Mini collected artifact inventory is incomplete')
    for name, digest in artifacts.items():
        path = source_root / plan['local_inputs'][name] if name == 'synapse-lie-server' else collected / name
        allowed = source_root if name == 'synapse-lie-server' else collected
        require(path.resolve().is_relative_to(allowed.resolve()) and path.is_file() and
                not path.is_symlink() and sha(path) == digest, 'Mini collected artifact changed: ' + name)
    admission = json.loads((collected / 'admission.json').read_bytes())
    return plan, verification, tail, admission


def main():
    require(not (H / 'masked-build-plan.json').exists(), 'A build plan already exists; no implicit refreeze')
    prior, verified, tail, admission = closed_predecessor(MINI, ROOT)
    controls = json.loads((H / 'masked-build-method-checks.json').read_bytes())
    require(controls['passed'] and controls['CPU_only'] and controls['new_GPU_work'] is False, 'Build method unverified')
    for name, digest in controls['source_sha256'].items():
        require(sha(H / name) == digest, 'Changed coordination source: ' + name)
    for name in ['review-contract-checks.json', 'owned-retirement-check.json', 'method-controls.json']:
        require(json.loads((H / name).read_bytes())['passed'] is True, 'Local method check failed')
    export = json.loads((PACKAGE / 'workspace-export.json').read_bytes())
    package_check = json.loads((PACKAGE / 'final-package-check.json').read_bytes())
    require(package_check['passed'] and export['passed'] and
            sha(PACKAGE / 'workspace.tar.gz') == export['archive_sha256'] == package_check['package_archive_sha256'] and
            sha(PACKAGE / 'workspace-inputs.json') == export['manifest_sha256'], 'Final Q8 capsule differs')
    for name, pin in json.loads((PACKAGE / 'workspace-inputs.json').read_bytes()).items():
        if name.startswith(('tools/', 'src/', 'include/', 'kernels/', 'third_party/')) or name == 'LICENSE':
            require(sha(ROOT / name) == pin['sha256'], 'Packaged production source changed: ' + name)
    spec = importlib.util.spec_from_file_location('q8_keeper', H / 'build-controller.py')
    keeper = importlib.util.module_from_spec(spec);spec.loader.exec_module(keeper)
    fixture = json.loads((H / 'validation-fixture.json').read_bytes())
    probe = dict(fixture, previous_registry_event=tail, model_assets=prior['model_assets'])
    # Collection verified the complete old registry bytes at retirement. Fetch
    # them afresh, require the same release tail, then run the retained live gate.
    source = keeper.HELPER_SOURCE + '\np=' + repr(probe) + '\nadmission=' + repr(admission) + '\n' + r'''
registry=Path(p['registry_path']).read_bytes()
assert json.loads(registry.splitlines()[-1])==p['previous_registry_event'],'Registry predecessor changed'
p['previous_registry_sha256']=digest(registry)
before=precheck(p)
pid=admission['supervisor_pid'];path=Path('/proc',str(pid),'stat')
if path.exists():
 fields=path.read_text().rsplit(') ',1)[1].split()
 assert fields[0]in ('Z','X')or int(fields[19])!=admission['supervisor_start_ticks'],'Original Mini keeper still live'
assert shutil.disk_usage(Path(p['registry_path']).parents[3]).free>=p['min_disk_free_bytes']
installed=[]
for row in p['installed_files']:
 path=Path(row['path']);actual=dict(path=row['path'],bytes=path.stat().st_size,sha256=sha_file(path))
 assert actual==row,'Installed SDK/tool changed'
 installed.append(actual)
precheck(p,before)
print(json.dumps(dict(passed=True,boot_id=p['boot_id'],previous_registry_sha256=digest(before),
 previous_registry_event=p['previous_registry_event'],installed_files=installed,model_assets=p['model_assets'],
 CPU_mc=thermal(p['cpu_limit_mc']),new_GPU_work=False,remote_stage=False)))
'''
    result = subprocess.run(['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
        '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
        'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -'],
        input=source.encode(), capture_output=True, timeout=55)
    for name, raw in [('preflight.stdout', result.stdout), ('preflight.stderr', result.stderr)]:
        with (H / name).open('xb') as output:output.write(raw)
    with (H / 'preflight-exit.json').open('x') as output:
        json.dump(dict(actual_exit_code=result.returncode, remote_stage=False, new_GPU_work=False), output)
    require(result.returncode == 0, 'Fresh read-only preflight failed; no admission plan frozen')
    live = json.loads(result.stdout)
    require(live['passed'] and live['previous_registry_event'] == tail, 'Predecessor changed during preflight')
    inputs = {name: str((PACKAGE / name if name.startswith('workspace') else H / name).relative_to(ROOT))
              for name in sorted(keeper.STAGED)}
    plan = dict(fixture, local_inputs=inputs, previous_registry_event=tail,
        previous_registry_sha256=live['previous_registry_sha256'], installed_files=live['installed_files'],
        model_assets=live['model_assets'], staged_sha256={name: sha(ROOT / path) for name, path in inputs.items()},
        staged_sizes={name: (ROOT / path).stat().st_size for name, path in inputs.items()},
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        local_source_inventory_sha256=sha(PACKAGE / 'workspace-inputs.json'),
        authorization='Standing user authorization for .157 optimization tests and necessary builds; original five FDs and ports owner-waived. One bounded GPU-masked private generic-Q8 CU/WGP build, imported unchanged native control, 16 host CTests, static/independent review, strong owned closure, release/external verification. No GPU/model forward, model payload hash/conversion, remote installation, tuning, foreign cleanup, deployment or future grant.',
        predecessor=dict(label=prior['label'], plan_sha256=verified['plan_sha256'],
            strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256'],
            original_operational_passed=verified['original_operational_passed'],
            original_quality_verdicts_preserved=True, external_retirement_passed=True))
    plan.pop('test_fixture_only_not_admission', None)
    keeper.validate(plan)
    with (H / 'masked-build-plan.json').open('x') as output:
        json.dump(plan, output, sort_keys=True, indent=2);output.write('\n')
    with (H / 'masked-build-plan.sha256').open('x') as output:output.write(sha(H / 'masked-build-plan.json') + '\n')
    launcher_inputs = {name: sha(H / name) for name in ['masked-build-plan.json', 'masked-build-plan.sha256',
        'build-controller.py', 'owned-build-helpers.py', 'build-case.py', 'build-review.py',
        'launch-build.py', 'drive-build.py', 'external-build-check.py', 'collect-build.py', 'safe-extraction.py']}
    with (H / 'launcher-inputs.json').open('x') as output:
        json.dump(launcher_inputs, output, indent=2);output.write('\n')
    print(json.dumps(dict(passed=True, plan_sha256=sha(H / 'masked-build-plan.json'), GPU_admitted=False, future_grant=False)))


if __name__ == '__main__':
    main()
