# SPDX-License-Identifier: MIT
"""Freeze the shared-model Q8 hint host link after successful operator retirement."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
E = H.parent
PARENT = E/'r861-q8-weight-cache-hint-component'
SDK_SOURCE = H/'validation-fixture.json'
PREP = H


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    assert not (H/'masked-build-plan.json').exists(), 'No implicit refreeze'
    driver=read(PARENT/'actual-window-driver-result.json')
    assert driver['actual_child_exit_code']==0 and not driver['timeout'] and driver['error'] is None
    old=read(PARENT/'window-plan.json');root=PARENT/old['label']
    verified=read(PARENT/'verification.json');external=read(PARENT/'external-check.json')
    strong=read(root/'strong-closure.json');release=read(root/'release.json')
    assert verified['passed'] and verified['external_passed'] and verified['full_array_CPU_replay'] and external['passed']
    assert sha(PARENT/'window-plan.json')==sha(root/'plan.json')==strong['plan_sha256']==release['plan_sha256']
    assert sha(root/'strong-closure.json')==verified['strong_sha256']==release['strong_closure_sha256']
    assert sha(root/'release.json')==verified['release_sha256']==external['release_sha256']
    assert strong['passed'] and release['passed'] and release['future_grant']is False
    assert read(PARENT/'external-check-exit.json')['actual_exit_code']==0
    assert external['boot_matches'] and external['receipts_match'] and external['model_metadata_unchanged']
    assert len(external['scans'])==2
    assert all(not scan['owned_pids'] and not scan['kfd'] and not any(scan['groups'].values())for scan in external['scans'])
    replay=read(PARENT/'remote-full-array-replay.json')
    assert replay['passed'] and replay['identical_to_frozen_review'] and replay['artifact_hashes_verified']==strong['artifact_hashes']
    assert len(strong['artifact_hashes'])==verified['artifact_hashes_verified']==32
    for name,digest in strong['artifact_hashes'].items():
        path=root/name
        if path.exists():assert sha(path)==digest,name
        else:assert name=='numerical/arrays.bin.gz' and replay['artifact_hashes_verified'][name]==digest
    local=E/'r862-q8-weight-hint-model-integration'
    assert read(local/'host-checks.json')['passed'] and read(local/'sanitizer-resume-proof.json')['passed']
    assert read(local/'sanitizer-resume-thermal/result.json')['exit_code']==0
    spec = importlib.util.spec_from_file_location('hc_keeper', H/'build-controller.py')
    keeper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(keeper)
    checks = read(H/'masked-build-method-checks.json')
    assert checks['passed'] and checks['refused_mutations'] == 48
    assert checks['exact_reused_lifecycle_helpers'] == 18
    for name, digest in checks['source_sha256'].items(): assert sha(H/name) == digest,name
    package = read(PREP/'package-verification.json')
    assert package['passed'] and sha(PREP/'package/workspace.tar.gz') == package['archive_sha256']
    assert sha(PREP/'package/workspace-inputs.json') == package['manifest_sha256']
    for name, record in read(PREP/'package/workspace-inputs.json').items():
        if name.startswith(('tools/','include/','src/','kernels/','tests/')) or name == 'LICENSE':
            assert sha(ROOT/name) == record['sha256'],name
    plan = read(H/'validation-fixture.json')
    sdk = {row['path']:row for row in read(SDK_SOURCE)['installed_files']}
    assert set(keeper.INSTALLED).issubset(sdk)
    plan.update(boot_id=old['boot_id'],registry_path=old['registry_path'],
                model_assets=old['model_assets'],previous_registry_event=external['registry_tail'],
                installed_files=[sdk[name] for name in keeper.INSTALLED])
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
    result = subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
        '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157',
        'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -'],
        input=source.encode(),capture_output=True,timeout=55)
    for name, raw in [('preflight.stdout',result.stdout),('preflight.stderr',result.stderr)]:
        with (H/name).open('xb') as stream: stream.write(raw)
    (H/'preflight-exit.json').write_text(json.dumps(dict(actual_exit_code=result.returncode))+'\n')
    assert result.returncode == 0,result.stderr.decode(errors='replace')
    live = json.loads(result.stdout)
    assert live['passed']
    plan.update(previous_registry_sha256=live['previous_registry_sha256'],
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        source_capsule_matches_current_tree=True,
        source_has_frozen_uncommitted_qualification_updates=True,
        predecessor=dict(label=old['label'],plan_sha256=sha(PARENT/'window-plan.json'),workload_passed=True,original_operator_qualification_verified=True,
                         strong_sha256=verified['strong_sha256'],release_sha256=verified['release_sha256']),
        authorization='Standing owner authorization for necessary .157 optimization work and masked HIP-linked builds,CPU100C,GLM off,owner-waived FDs/ports. Reuse the exact GPU-qualified Q8 hint object and all39 selected R757 numerical images without numerical recompilation or model executor change. Compile only shared C17 private submission glue and two host-only HIP units,execute31actual CTests including actual-key and ASan/UBSan/LSan checks,and link bench/server/captured clients. Preserve native fallback,prefill,MTP and all existing numerical fixes. No GPU/model forward,install,tuning,cleanup,deployment,default promotion or future grant.')
    plan.pop('test_fixture_only_not_admission')
    for name in keeper.STAGED:
        path = ROOT/plan['local_inputs'][name]
        assert sha(path) == plan['staged_sha256'][name] and path.stat().st_size == plan['staged_sizes'][name]
    keeper.validate(plan)
    with (H/'masked-build-plan.json').open('x') as stream:
        json.dump(plan,stream,indent=2,sort_keys=True)
        stream.write('\n')
    (H/'masked-build-plan.sha256').write_text(sha(H/'masked-build-plan.json')+'\n')
    names = ['masked-build-plan.json','masked-build-plan.sha256','build-controller.py','owned-build-helpers.py',
             'build-case.py','build-review.py','launch-build.py','drive-build.py',
             'external-build-check.py','collect-build.py','safe-extraction.py']
    (H/'launcher-inputs.json').write_text(json.dumps({name:sha(H/name) for name in names},indent=2)+'\n')
    print(json.dumps(dict(passed=True,plan_sha256=sha(H/'masked-build-plan.json'),
                         GPU_or_build_admitted=False,future_grant=False)))


if __name__ == '__main__':
    main()
