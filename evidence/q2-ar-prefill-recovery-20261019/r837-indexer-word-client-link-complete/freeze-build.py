# SPDX-License-Identifier: MIT
"""Freeze the exact-object link against failed-but-externally-retired R835."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[2]
P = H.parent/'r835-indexer-word-client-link-amd'
read = lambda p:json.loads(p.read_bytes())


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    assert not (H/'masked-build-plan.json').exists(),'No implicit refreeze'
    spec=importlib.util.spec_from_file_location('link_keeper',H/'build-controller.py')
    keeper=importlib.util.module_from_spec(spec);spec.loader.exec_module(keeper)
    plan=read(H/'validation-fixture.json');old=read(P/'masked-build-plan.json');root=P/old['label']
    verified=read(P/'verification.json');external=read(P/'external-check.json')
    strong=read(root/'strong-closure.json');release=read(root/'release.json')
    # A failed static-reader build may be a retired predecessor. Its original
    # workload verdict is preserved;only independently verified retirement
    # permits a new window. Never rewrite that failure into successful work.
    assert verified['passed'] is False and strong['passed'] is False and release['passed'] is False
    assert verified['full_build_outputs_collected'] and verified['artifact_hashes_verified']==615
    assert verified['external_passed'] and external['passed']
    assert read(P/'external-check-exit.json')['actual_exit_code']==0
    assert sha(P/'masked-build-plan.json')==sha(root/'plan.json')==strong['plan_sha256']==release['plan_sha256']
    assert sha(root/'strong-closure.json')==verified['strong_sha256']==release['strong_closure_sha256']
    assert sha(root/'release.json')==verified['release_sha256']==external['release_sha256']
    assert release['future_grant'] is False
    assert external['boot_matches'] and external['model_metadata_unchanged'] and external['receipts_match']
    assert len(external['scans'])==2 and all(not v['owned_pids'] and not v['kfd'] and
        not any(v['groups'].values()) for v in external['scans'])
    assert len(strong['artifact_hashes'])==615
    for name,digest in strong['artifact_hashes'].items():
        assert not (root/name).is_symlink() and sha(root/name)==digest,name
    corrected=read(H.parent/'r832-indexer-word-static-audit-complete/final-checks.json')
    assert corrected['passed']
    method=read(H/'masked-build-method-checks.json')
    assert method['passed'] and method['refused_mutations']==48 and method['exact_reused_lifecycle_helpers']==18
    for name,digest in method['source_sha256'].items():assert sha(H/name)==digest,name
    package=read(H/'preparation.json')
    assert package['passed'] and sha(H/'package/workspace.tar.gz')==package['archive_sha256']
    assert sha(H/'package/workspace-inputs.json')==package['manifest_sha256']
    for name,pin in read(H/'package/workspace-inputs.json').items():
        if name.startswith(('tools/','include/','src/','kernels/','third_party/')) or name=='LICENSE':
            assert sha(R/name)==pin['sha256'],name
    plan.update(previous_registry_event=external['registry_tail'])
    admission=read(root/'admission.json')
    remote=keeper.HELPER_SOURCE+'\np='+repr(plan)+'\nadmission='+repr(admission)+'\n'+r'''
raw=Path(p['registry_path']).read_bytes()
assert json.loads(raw.splitlines()[-1])==p['previous_registry_event'],'Registry predecessor changed'
p['previous_registry_sha256']=digest(raw)
before=precheck(p)
proc=Path('/proc',str(admission['supervisor_pid']),'stat')
if proc.exists():
 fields=proc.read_text().rsplit(') ',1)[1].split()
 assert fields[0]in('Z','X')or int(fields[19])!=admission['supervisor_start_ticks'],'Old keeper still live'
assert shutil.disk_usage(Path(p['registry_path']).parents[3]).free>=p['min_disk_free_bytes']
for v in p['installed_files']:
 path=Path(v['path'])
 assert path.stat().st_size==v['bytes']and sha_file(path)==v['sha256'],'SDK changed'
precheck(p,before)
print(json.dumps(dict(passed=True,previous_registry_sha256=digest(before),CPU_mc=thermal(p['cpu_limit_mc']),remote_stage=False,new_GPU_work=False)))
'''
    child=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
        '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157',
        'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -'],
        input=remote.encode(),capture_output=True,timeout=55)
    for name,body in [('preflight.stdout',child.stdout),('preflight.stderr',child.stderr)]:
        with (H/name).open('xb')as f:f.write(body)
    (H/'preflight-exit.json').write_text(json.dumps(dict(actual_exit_code=child.returncode))+'\n')
    assert child.returncode==0,child.stderr.decode(errors='replace')
    live=json.loads(child.stdout);assert live['passed']
    plan.update(previous_registry_sha256=live['previous_registry_sha256'],
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
        source_has_frozen_uncommitted_qualification_updates=True,
        predecessor=dict(label=old['label'],plan_sha256=sha(P/'masked-build-plan.json'),
            strong_sha256=verified['strong_sha256'],release_sha256=verified['release_sha256'],
            original_workload_passed=False,independent_external_retirement_passed=True),
        authorization='Standing owner authorization for necessary .157 optimization tests and masked builds,CPU100C,GLM off,owner-waived FDs/ports. One private complete-array indexer qualifier link using exact existing native mark,selected four-query scorer and R835 word-mark objects. No numerical kernel recompilation;seven actual CPU CTests,complete embedded images/reached-function and compile-record audit. GPU stays masked;no model forward/payload hash/conversion,install,tuning,cleanup,deployment/default change or future grant.')
    plan.pop('test_fixture_only_not_admission')
    for name in keeper.STAGED:
        path=R/plan['local_inputs'][name]
        assert sha(path)==plan['staged_sha256'][name] and path.stat().st_size==plan['staged_sizes'][name]
    keeper.validate(plan)
    with (H/'masked-build-plan.json').open('x')as f:json.dump(plan,f,indent=2,sort_keys=True);f.write('\n')
    (H/'masked-build-plan.sha256').write_text(sha(H/'masked-build-plan.json')+'\n')
    names=['masked-build-plan.json','masked-build-plan.sha256','build-controller.py','owned-build-helpers.py',
        'build-case.py','build-review.py','launch-build.py','drive-build.py','external-build-check.py',
        'collect-build.py','safe-extraction.py']
    (H/'launcher-inputs.json').write_text(json.dumps({n:sha(H/n)for n in names},indent=2)+'\n')
    print(json.dumps(dict(passed=True,plan_sha256=sha(H/'masked-build-plan.json'),GPU_admitted=False,future_grant=False)))


if __name__ == '__main__':main()
