# SPDX-License-Identifier: MIT
"""Freeze only after exact Mini collection, then fresh read-only live gates."""
import datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

H=Path(__file__).resolve().parent;R=H.parents[2]
MINI=R/'evidence/halo-q2-mini-nothink-mtp-20261107-r871'
MINI_SHA='b21e1f71b6b86f8f4114dacf2782bf5dc7a15969c78eef4d0d219c7b1d9c2a9b'
read=lambda p:json.loads(p.read_bytes())


def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value)
    return value


def main():
    assert not(H/'masked-build-plan.json').exists(),'Frozen scope already exists; do not repeat'
    predecessor=module('exact_Mini_retirement',H/'predecessor.py')
    try:
        prior=predecessor.bind_collected(MINI,MINI.name,MINI_SHA)
    except predecessor.NotReady as error:
        print(json.dumps(dict(state='WAITING_FOR_ORIGINAL_MINI_COLLECTION',reason=str(error),
            admitted=False,remote_action=False,new_GPU_work=False,future_grant=False)))
        return 75
    for name in ('normal-method-checks.json','masked-build-method-checks.json','predecessor-checks.json','freeze-wait-checks.json'):
        record=read(H/name);assert record['passed']
        for source,pin in record['source_sha256'].items():assert sha(H/source)==pin,source
    export=read(H/'workspace-export.json')
    assert export['passed']and not export['remote_access']and not export['actual_build']
    assert sha(H/'package/workspace.tar.gz')==export['package_sha256']
    assert sha(H/'package/workspace-inputs.json')==export['manifest_sha256']
    keeper=module('normal_hint_keeper',H/'build-controller.py')
    p=read(H/'validation-fixture.json')
    p['previous_registry_event']=prior['registry_tail']
    assert p['boot_id']==prior['boot_id']
    source=keeper.HELPER_SOURCE+'\np='+repr(p)+'\nPRIOR='+repr(prior)+'\n'+r'''
base=Path(PRIOR['remote_root'])
for name,pin in PRIOR['local_terminal_receipt_sha256'].items():
 assert sha_file(base/name)==pin,name
release=json.loads((base/'release.json').read_bytes())
assert release['plan_sha256']==PRIOR['plan_sha256']
assert release['future_grant']is False
assert sha_file(base/'plan.json')==PRIOR['plan_sha256']
assert json.loads((base/'external-check-exit.json').read_bytes())['actual_exit_code']==0
def absent(pid,start):
 path=Path('/proc',str(pid),'stat')
 try:
  fields=path.read_text().rsplit(') ',1)[1].split()
 except (FileNotFoundError,ProcessLookupError):return
 assert fields[0]in('Z','X')or int(fields[19])!=start,'Original owned identity remains live'
absent(PRIOR['supervisor_pid'],PRIOR['supervisor_start_ticks'])
for row in PRIOR['owned_identities']:
 absent(row['pid'],row['start_ticks'])
 assert not group_members(row['process_group']),'Original owned group remains live'
raw=Path(p['registry_path']).read_bytes()
assert json.loads(raw.splitlines()[-1])==PRIOR['registry_tail'],'Fresh predecessor changed'
p['previous_registry_sha256']=digest(raw)
before=precheck(p)
assert not(Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']).exists()
for row in p['installed_files']:
 path=Path(row['path'])
 assert path.stat().st_size==row['bytes']and sha_file(path)==row['sha256'],str(path)
assert shutil.disk_usage(Path(p['registry_path']).parents[3]).free>=p['min_disk_free_bytes']
precheck(p,before)
print(json.dumps(dict(passed=True,previous_registry_sha256=digest(before),registry_tail=PRIOR['registry_tail'],
 original_supervisor_absent=True,original_owned_groups_absent=True,KFD_empty=True,
 SDK_inputs_unchanged=True,model_metadata_unchanged=True,temperatures=thermal(p['cpu_limit_mc']),
 remote_stage=False,admitted=False,GPU_used=False,future_grant=False)))
'''
    argv=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15',
        '-o','StrictHostKeyChecking=yes','paperboy@192.168.5.157',
        'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
    result=subprocess.run(argv,input=source.encode(),capture_output=True,timeout=55)
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    base=H/('freeze-live-'+stamp)
    base.with_suffix('.stdout').write_bytes(result.stdout)
    base.with_suffix('.stderr').write_bytes(result.stderr)
    base.with_suffix('.json').write_text(json.dumps(dict(actual_exit_code=result.returncode,
        read_only=True,new_GPU_work=False,source_sha256=hashlib.sha256(source.encode()).hexdigest()))+'\n')
    assert result.returncode==0,result.stderr.decode(errors='replace')
    live=json.loads(result.stdout)
    assert live['passed']and live['registry_tail']==prior['registry_tail']
    p.update(previous_registry_sha256=live['previous_registry_sha256'],
        predecessor=dict(label=prior['label'],plan_sha256=MINI_SHA,
            strong_sha256=prior['strong_sha256'],release_sha256=prior['release_sha256'],
            original_operational_passed=prior['original_operational_passed']),
        source_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=R,text=True).strip(),
        authorization='Standing direct owner authorization for .157 inference optimization qualification, '
            'CPU100C and owner-waived FDs/ports. One bounded GPU-masked public Q8 weight-hint '
            'normal build after actual original Mini retirement. Preserve native38 GPU images, MTP '
            'views, HTTP fix and ordinary non-MTP scope; public CMake,38 CPU CTests and three shared '
            'clients. No model/GPU forward, model payload hash, install, tuning, deployment, cleanup '
            'of foreign resources, normal artifact promotion, reservation or future grant.')
    p.pop('test_fixture_only_not_admission')
    p['local_freeze_validation']={n:sha(H/n)for n in('freeze-build.py','predecessor.py',
        'predecessor-checks.json','freeze-wait-checks.json','normal-method-checks.json','masked-build-method-checks.json','workspace-export.json')}
    for name in keeper.STAGED:
        path=R/p['local_inputs'][name]
        assert path.stat().st_size==p['staged_sizes'][name]and sha(path)==p['staged_sha256'][name],name
    keeper.validate(p)
    (H/'verified-predecessor.json').write_text(json.dumps(prior,indent=2)+'\n')
    (H/'masked-build-plan.json').write_text(json.dumps(p,sort_keys=True,indent=2)+'\n')
    (H/'masked-build-plan.sha256').write_text(sha(H/'masked-build-plan.json')+'\n')
    names=['masked-build-plan.json','masked-build-plan.sha256','build-controller.py',
        'owned-build-helpers.py','build-case.py','build-review.py','launch-build.py','drive-build.py',
        'external-build-check.py','collect-build.py','safe-extraction.py']
    (H/'launcher-inputs.json').write_text(json.dumps({n:sha(H/n)for n in names},indent=2)+'\n')
    print(json.dumps(dict(passed=True,plan_sha256=sha(H/'masked-build-plan.json'),
        predecessor_label=prior['label'],admitted=False,remote_stage=False,new_GPU_work=False,future_grant=False)))
    return 0


if __name__=='__main__':
    raise SystemExit(main())
