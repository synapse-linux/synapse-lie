# SPDX-License-Identifier: MIT
"""Freeze one paired model host build against the independently retired R814."""
import hashlib,importlib.util,json,subprocess
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
P=E/'r819-q8-semantic-model-build'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def verify_closed_artifacts(old,strong,root):
    # Original clients are retained at their frozen R816 build paths; the
    # R817 evidence transport intentionally avoids duplicate executable copies.
    for name,pin in strong['artifact_hashes'].items():
        path=R/old['local_inputs'][name]if name in ('qwen-control','qwen-candidate')else root/name
        assert sha(path)==pin,name
    return len(strong['artifact_hashes'])


def predecessor_integrity(old,verified,external,strong,release,evidence):
    assert old['label']=='lie-q8-semantic-model-build-20261106-r819'
    assert verified['passed']is False and verified['external_passed']is True
    assert strong['passed']is False and release['passed']is False
    assert external['passed'] and external['boot_matches'] and external['receipts_match']
    assert external['model_metadata_unchanged'] and release['future_grant']is False
    assert evidence['failure_evidence_verified'] and evidence['external_retirement_passed']
    assert evidence['failed_command']=='link-control-bench' and evidence['actual_build_exit_code']==1
    assert evidence['actual_CTests']==12 and evidence['CTests_all_passed']is True
    assert evidence['complete_paired_model_build']is False
    assert evidence['retained_batch_requires_legacy_Moe_symbol']
    assert len(evidence['missing_original_strong_executor_symbols'])==3
    assert evidence['model_inference']is False and evidence['model_performance_measured']is False
    assert evidence['strong_sha256']==verified['strong_sha256']==release['strong_closure_sha256']
    assert evidence['release_sha256']==verified['release_sha256']==external['release_sha256']
    assert strong['commands']==[dict(role='build',actual_exit_code=1)]
    assert len(external['scans'])==2
    assert all(not s['owned_pids']and not s['kfd']and not any(s['groups'].values())for s in external['scans'])
    assert verified['artifact_hashes_verified']==len(strong['artifact_hashes'])==7158


def main():
    assert not(H/'masked-build-plan.json').exists(),'No implicit refreeze'
    spec=importlib.util.spec_from_file_location('keeper',H/'build-controller.py')
    keeper=importlib.util.module_from_spec(spec);spec.loader.exec_module(keeper)
    precheck_controls=read(H/'predecessor-checks.json')
    assert precheck_controls['passed'] and precheck_controls['failed_workload_not_relabelled']
    assert precheck_controls['refused_mutations']==26
    p=read(H/'validation-fixture.json');old=read(P/'masked-build-plan.json')
    verified=read(P/'verification.json');external=read(P/'external-check.json');root=P/old['label']
    strong=read(root/'strong-closure.json');release=read(root/'release.json')
    evidence=read(P/'analysis.json')
    predecessor_integrity(old,verified,external,strong,release,evidence)
    assert sha(P/'masked-build-plan.json')==sha(root/'plan.json')==strong['plan_sha256']==release['plan_sha256']
    assert sha(root/'strong-closure.json')==verified['strong_sha256']==release['strong_closure_sha256']
    assert sha(root/'release.json')==verified['release_sha256']==external['release_sha256']
    assert strong['passed']is False and release['passed']is False and release['future_grant']is False
    assert read(P/'actual-masked-build-driver-result.json')['actual_child_exit_code']==1
    assert external['boot_matches'] and external['model_metadata_unchanged'] and external['receipts_match']
    assert len(external['scans'])==2 and all(not x['owned_pids'] and not x['kfd'] and
        not any(x['groups'].values())for x in external['scans'])
    assert len(strong['artifact_hashes'])==verified['artifact_hashes_verified']==7158
    assert verify_closed_artifacts(old,strong,root)==7158
    checks=read(H/'masked-build-method-checks.json')
    assert checks['passed'] and checks['refused_mutations']==48 and checks['exact_reused_lifecycle_helpers']==18
    for name,pin in checks['source_sha256'].items():assert sha(H/name)==pin,name
    repaired=read(E/'r820-q8-caller-ABI-compatibility/analysis.json')
    assert repaired['passed'] and repaired['actual_local_unit_tests']==10
    assert repaired['source_expression_programs']==12
    assert repaired['full_model_compilation_verified']is False
    assert repaired['predecessor_release_sha256']==verified['release_sha256']
    for name,pin in repaired['source_sha256'].items():assert sha(R/name)==pin,name
    exported=read(H/'preparation.json');checked=read(H/'actual-package-check.json')
    assert exported['passed'] and checked['passed'] and checked['actual_bounded_stage_decoder']
    assert sha(H/'package/workspace.tar.gz')==exported['archive_sha256']==checked['archive_sha256']
    assert sha(H/'package/workspace-inputs.json')==exported['manifest_sha256']==checked['manifest_sha256']
    for name,pin in exported['source_changes'].items():assert sha(R/name)==pin,name
    p.update(boot_id=old['boot_id'],registry_path=old['registry_path'],
        model_assets=old['model_assets'],previous_registry_event=external['registry_tail'])
    admission=read(root/'admission.json')
    query=keeper.HELPER_SOURCE+'\np='+repr(p)+'\nadmission='+repr(admission)+'\n'+r'''
raw=Path(p['registry_path']).read_bytes()
assert json.loads(raw.splitlines()[-1])==p['previous_registry_event'],'Registry predecessor changed'
p['previous_registry_sha256']=digest(raw)
before=precheck(p)
proc=Path('/proc',str(admission['supervisor_pid']),'stat')
if proc.exists():
 fields=proc.read_text().rsplit(') ',1)[1].split()
 assert fields[0]in ('Z','X')or int(fields[19])!=admission['supervisor_start_ticks'],'Previous keeper still live'
assert not(Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']).exists()
assert shutil.disk_usage(Path(p['registry_path']).parents[3]).free>=p['min_disk_free_bytes']
for row in p['installed_files']:
 path=Path(row['path'])
 assert path.stat().st_size==row['bytes']and sha_file(path)==row['sha256'],'SDK/link input changed: '+str(path)
precheck(p,before)
print(json.dumps(dict(passed=True,previous_registry_sha256=digest(before),
 previous_registry_event=p['previous_registry_event'],CPU_mc=thermal(p['cpu_limit_mc']),remote_stage=False,GPU_used=False)))
'''
    child=subprocess.run(['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
        '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157',
        'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -'],
        input=query.encode(),capture_output=True,timeout=55)
    for name,raw in [('preflight.stdout',child.stdout),('preflight.stderr',child.stderr)]:
        with(H/name).open('xb')as f:f.write(raw)
    (H/'preflight-exit.json').write_text(json.dumps(dict(actual_exit_code=child.returncode))+'\n')
    assert child.returncode==0,child.stderr.decode(errors='replace')
    live=json.loads(child.stdout);assert live['passed']
    p.update(previous_registry_sha256=live['previous_registry_sha256'],
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
        source_has_frozen_uncommitted_qualification_updates=True,
        predecessor=dict(label=old['label'],plan_sha256=sha(P/'masked-build-plan.json'),
            strong_sha256=verified['strong_sha256'],release_sha256=verified['release_sha256']),
        authorization='Standing owner authorization for necessary .157 optimization tests and masked builds, CPU100C, GLM off, owner-waived FDs/ports. One paired shared-C17 model host build including complete CPP/header propagation and twelve source-expression programs,retained ABI consumer and 13 actual focused CTests over selected R757 and exact qualified R805 generic-Q8 object. No numerical GPU source compile, GPU/model forward, payload hash/conversion, install/tuning/foreign cleanup/deploy/merge or future grant.')
    p.pop('test_fixture_only_not_admission')
    for name in keeper.STAGED:
        path=R/p['local_inputs'][name]
        assert sha(path)==p['staged_sha256'][name] and path.stat().st_size==p['staged_sizes'][name]
    keeper.validate(p)
    with(H/'masked-build-plan.json').open('x')as f:json.dump(p,f,indent=2,sort_keys=True);f.write('\n')
    (H/'masked-build-plan.sha256').write_text(sha(H/'masked-build-plan.json')+'\n')
    names=['masked-build-plan.json','masked-build-plan.sha256','build-controller.py','owned-build-helpers.py',
        'build-case.py','build-review.py','launch-build.py','drive-build.py','external-build-check.py',
        'collect-build.py','safe-extraction.py']
    (H/'launcher-inputs.json').write_text(json.dumps({n:sha(H/n)for n in names},indent=2)+'\n')
    print(json.dumps(dict(passed=True,plan_sha256=sha(H/'masked-build-plan.json'),GPU_admitted=False,future_grant=False)))


if __name__=='__main__':main()
