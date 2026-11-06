# SPDX-License-Identifier: MIT
"""Freeze only after R822 collection, exact replay, publication and retirement."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
P = H.parent/'r822-q8-compatible-model256k'
read = lambda p:json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f, 'sha256').hexdigest()


def main():
    assert not (H/'masked-build-plan.json').exists(), 'No implicit refreeze'
    spec = importlib.util.spec_from_file_location('keeper', H/'build-controller.py')
    keeper = importlib.util.module_from_spec(spec);spec.loader.exec_module(keeper)
    plan = read(H/'validation-fixture.json')
    old = read(P/'window-plan.json');root = P/old['label']
    verified = read(P/'verification.json');external = read(P/'external-check.json')
    measured = read(P/'result.json');replay = read(P/'independent-exact-CPU-replay.json')
    strong = read(root/'strong-closure.json');release = read(root/'release.json')
    assert verified['passed'] and verified['external_passed'] and external['passed']
    assert measured['passed'] and measured['owned_GPU_work_remaining'] is False and replay['passed']
    assert sha(P/'window-plan.json') == sha(root/'plan.json') == strong['plan_sha256'] == release['plan_sha256']
    assert sha(root/'strong-closure.json') == verified['strong_sha256'] == release['strong_closure_sha256']
    assert sha(root/'release.json') == verified['release_sha256'] == external['release_sha256']
    assert release['future_grant'] is False and strong['passed'] and release['passed']
    # R822's collector asserts the external command's actual return code but
    # stores its own terminal thermal/monitor result, not the older build-only
    # external-check-exit filename. Bind that actual collector and its code.
    collection = read(P/'completion-collection-thermal/result.json')
    monitor = read(P/'completion-driver-result.json')
    assert collection['exit_code'] == collection['child_exit_code'] == 0 and collection['reason'] is None
    assert monitor['passed'] and monitor['stages'] == [
        dict(role='collection', actual_exit_code=0), dict(role='saved_CPU_replay', actual_exit_code=0)]
    assert sha(P/'collect.py') == read(P/'completion-driver-start.json')['source_sha256']['collect.py']
    assert sha(P/'external-check.py') == verified['external_checker_sha256']
    assert external['boot_matches'] and external['model_metadata_unchanged'] and external['receipts_match']
    assert len(external['scans']) == 2 and all(
        not row['owned_pids'] and not row['kfd'] and not any(row['groups'].values()) for row in external['scans'])
    assert len(strong['artifact_hashes']) == verified['artifact_hashes_verified'] > 0
    for name, pin in strong['artifact_hashes'].items():
        # Exactly the same two retained-binary mappings used by the qualified
        # R822 collector. No other absent artifact receives a fallback path.
        if name in ('qwen-control', 'qwen-candidate'):
            asset = R/old['local_inputs'][name]
            assert pin == old['staged_sha256'][name]
            assert asset.stat().st_size == old['staged_sizes'][name]
        else:
            asset = root/name
        assert not asset.is_symlink() and sha(asset) == pin, name
    controls = read(H/'masked-build-method-checks.json')
    assert controls['passed'] and controls['refused_mutations'] == 48
    assert controls['exact_reused_lifecycle_helpers'] == 18
    for name, pin in controls['source_sha256'].items():assert sha(H/name) == pin, name
    exported = read(H/'preparation.json')
    assert exported['passed'] and sha(H/'package/workspace.tar.gz') == exported['archive_sha256']
    assert sha(H/'package/workspace-inputs.json') == exported['manifest_sha256']
    for name, pin in read(H/'package/workspace-inputs.json').items():
        if name.startswith(('tools/', 'include/', 'src/', 'kernels/', 'tests/', 'third_party/')) or name == 'LICENSE':
            assert sha(R/name) == pin['sha256'], name
    plan.update(boot_id=old['boot_id'], registry_path=old['registry_path'],
                model_assets=old['model_assets'], previous_registry_event=external['registry_tail'])
    admission = read(root/'admission.json')
    source = keeper.HELPER_SOURCE+'\np='+repr(plan)+'\nadmission='+repr(admission)+'\n'+r'''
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
        with (H/name).open('xb') as f:f.write(raw)
    (H/'preflight-exit.json').write_text(json.dumps(dict(actual_exit_code=child.returncode))+'\n')
    assert child.returncode == 0, child.stderr.decode(errors='replace')
    live = json.loads(child.stdout);assert live['passed']
    plan.update(previous_registry_sha256=live['previous_registry_sha256'],
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=R, text=True).strip(),
        source_has_frozen_uncommitted_qualification_updates=True,
        predecessor=dict(label=old['label'], plan_sha256=sha(P/'window-plan.json'),
                         strong_sha256=verified['strong_sha256'], release_sha256=verified['release_sha256']),
        authorization='Standing owner authorization for necessary .157 optimization tests and masked HIP builds, CPU100C, GLM off, owner-waived FDs/ports. One private indexer word-publication build: two HIP objects (unlinked native extraction sentinel and candidate), seven focused CPU CTests and independent full native/private image, ABI, resources and numerical-descriptor audit. Exact native control image imported without recompilation. No GPU/model forward, model payload hash, remote install, tuning, cleanup, deployment or future grant.')
    plan.pop('test_fixture_only_not_admission')
    for name in keeper.STAGED:
        p = R/plan['local_inputs'][name]
        assert sha(p) == plan['staged_sha256'][name] and p.stat().st_size == plan['staged_sizes'][name]
    keeper.validate(plan)
    with (H/'masked-build-plan.json').open('x') as f:json.dump(plan, f, indent=2, sort_keys=True);f.write('\n')
    (H/'masked-build-plan.sha256').write_text(sha(H/'masked-build-plan.json')+'\n')
    names = ['masked-build-plan.json', 'masked-build-plan.sha256', 'build-controller.py', 'owned-build-helpers.py',
        'build-case.py', 'build-review.py', 'launch-build.py', 'drive-build.py',
        'external-build-check.py', 'collect-build.py', 'safe-extraction.py']
    (H/'launcher-inputs.json').write_text(json.dumps({n:sha(H/n) for n in names}, indent=2)+'\n')
    print(json.dumps(dict(passed=True, plan_sha256=sha(H/'masked-build-plan.json'), GPU_admitted=False, future_grant=False)))


if __name__ == '__main__':main()
