# SPDX-License-Identifier: MIT
"""Freeze one bounded GPU-masked model build against the actual R838 release."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent;R=H.parents[2];P=H.parent/'r838-indexer-word-operator'
read=lambda p:json.loads(p.read_bytes())


def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    assert not (H/'masked-build-plan.json').exists(),'No implicit refreeze'
    spec=importlib.util.spec_from_file_location('keeper',H/'build-controller.py')
    k=importlib.util.module_from_spec(spec);spec.loader.exec_module(k)
    plan=read(H/'validation-fixture.json');v=read(P/'verification.json');external=read(P/'external-check.json')
    old=read(P/'window-plan.json');root=P/old['label']
    strong,release=read(root/'strong-closure.json'),read(root/'release.json')
    assert v['passed'] and v['external_passed'] and external['passed']
    assert strong['passed'] and release['passed'] and release['future_grant']is False
    assert sha(P/'window-plan.json')==sha(root/'plan.json')==strong['plan_sha256']==release['plan_sha256']
    assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
    assert sha(root/'release.json')==v['release_sha256']==external['release_sha256']
    assert len(strong['artifact_hashes'])==v['artifact_hashes_verified']==34
    for name,digest in strong['artifact_hashes'].items():assert sha(root/name)==digest,name
    assert read(P/'actual-window-driver-result.json')['actual_child_exit_code']==0
    assert read(P/'external-check-exit.json')['actual_exit_code']==0
    assert external['boot_matches'] and external['model_metadata_unchanged'] and external['receipts_match']
    assert len(external['scans'])==2 and all(not x['kfd']and not x['owned_pids']and
        not any(x['groups'].values())for x in external['scans'])
    checks=read(H/'masked-build-method-checks.json');package=read(H/'actual-package-check.json')
    assert checks['passed'] and checks['refused_mutations']==48 and checks['exact_reused_lifecycle_helpers']==18
    assert package['passed'] and package['declared_test_names']==30 and package['test_report_refusals']==6
    assert read(H/'method-thermal/result.json')['exit_code']==read(H/'package-thermal/result.json')['exit_code']==0
    for name,digest in checks['source_sha256'].items():assert sha(H/name)==digest,name
    assert sha(H/'package/workspace.tar.gz')==package['archive_sha256']
    assert sha(H/'package/workspace-inputs.json')==package['manifest_sha256']
    for name,digest in read(H/'preparation.json')['source_changes'].items():assert sha(R/name)==digest,name
    tail=external['registry_tail'];plan['previous_registry_event']=tail
    assert tail['event']=='window_release'and tail['label']==old['label']and tail['receipt_sha256']==v['release_sha256']
    remote=k.HELPER_SOURCE+'\np='+repr(plan)+'\n'+r'''
signal.alarm(40)
raw=Path(p['registry_path']).read_bytes()
assert json.loads(raw.splitlines()[-1])==p['previous_registry_event'],'Registry predecessor changed'
p['previous_registry_sha256']=digest(raw)
before=precheck(p)
assert not (Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']).exists()
assert shutil.disk_usage(Path(p['registry_path']).parents[3]).free>=p['min_disk_free_bytes']
for row in p['installed_files']:
 path=Path(row['path'])
 assert path.stat().st_size==row['bytes']and sha_file(path)==row['sha256'],'SDK/retained input changed'
precheck(p,before)
print(json.dumps(dict(passed=True,registry_sha256=digest(before),CPU_mc=thermal(p['cpu_limit_mc']),
 remote_stage=False,new_GPU_work=False)))
'''
    child=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
        '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157',
        'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -'],
        input=remote.encode(),capture_output=True,timeout=55)
    (H/'preflight.stdout').write_bytes(child.stdout);(H/'preflight.stderr').write_bytes(child.stderr)
    (H/'preflight-exit.json').write_text(json.dumps(dict(actual_exit_code=child.returncode))+'\n')
    assert child.returncode==0,child.stderr.decode(errors='replace')
    live=json.loads(child.stdout);assert live['passed']
    plan.update(previous_registry_sha256=live['registry_sha256'],
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
        source_has_frozen_uncommitted_qualification_updates=True,
        predecessor=dict(label=old['label'],plan_sha256=sha(P/'window-plan.json'),
            strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
            independent_external_retirement_passed=True),
        authorization='Standing owner authorization for necessary .157 optimization builds/tests,CPU100C,GLM off,owner-waived FDs/ports. One private shared C17/model word-mark build;one existing four-query numerical body compile,qualified word object reused,30actual CTests,full shared model ABI/archive/image review. GPU remains masked,no model forward/payload hash/conversion,install,tuning,cleanup,deployment/default change or future grant.')
    plan.pop('test_fixture_only_not_admission')
    for name in k.STAGED:
        p=R/plan['local_inputs'][name]
        assert sha(p)==plan['staged_sha256'][name] and p.stat().st_size==plan['staged_sizes'][name]
    k.validate(plan)
    with (H/'masked-build-plan.json').open('x')as f:json.dump(plan,f,indent=2,sort_keys=True);f.write('\n')
    (H/'masked-build-plan.sha256').write_text(sha(H/'masked-build-plan.json')+'\n')
    names=['masked-build-plan.json','masked-build-plan.sha256','build-controller.py','owned-build-helpers.py',
        'build-case.py','build-review.py','launch-build.py','drive-build.py','external-build-check.py',
        'collect-build.py','safe-extraction.py']
    (H/'launcher-inputs.json').write_text(json.dumps({n:sha(H/n)for n in names},indent=2)+'\n')
    print(json.dumps(dict(passed=True,plan_sha256=sha(H/'masked-build-plan.json'),GPU_admitted=False,future_grant=False)))


if __name__=='__main__':main()
