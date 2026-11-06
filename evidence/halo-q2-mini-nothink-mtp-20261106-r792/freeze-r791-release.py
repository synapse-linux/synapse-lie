# SPDX-License-Identifier: MIT
"""Freeze original Mini after exact failed-guard retirement and qualified R790 build."""
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent
ROOT=H.parents[1]
PRIOR=H.parent/'halo-q2-mini-nothink-mtp-20261106-r791'


def sha(path):
    with path.open('rb')as source:return hashlib.file_digest(source,'sha256').hexdigest()


def readiness():
    verification=json.loads((PRIOR/'collection-verification.json').read_bytes())
    expected=(PRIOR/'window-plan.sha256').read_text().strip()
    assert verification['passed']is True and verification['inventory_verified']is True
    assert verification['external_passed']is True and verification['artifact_hashes_verified']==272
    assert verification['original_operational_passed']is False and verification['original_review_passed']is False
    assert sha(PRIOR/'window-plan.json')==expected==verification['plan_sha256']
    plan=json.loads((PRIOR/'window-plan.json').read_bytes())
    directory=PRIOR/plan['label']
    assert sha(directory/'strong-closure.json')==verification['strong_sha256']
    assert sha(directory/'release.json')==verification['release_sha256']
    assert json.loads((directory/'external-check.json').read_bytes())['passed']is True
    session=json.loads((directory/'q2/session.json').read_bytes())
    assert session['error']=="AssertionError('No actual prefix-cache reuse in application admission')"
    assert session['server_actual_exit_code']==0 and session['commands']==[] and session['task_results']==[]
    names=['admission-response.json',*[f'prefix-probe-{i}-response.json'for i in (1,2,3)]]
    for name,tokens in zip(names,(33,180,337,504)):
        reply=json.loads((directory/'q2'/name).read_bytes())
        assert reply['usage']['prompt_tokens']==tokens
        assert reply['choices'][0]['message']['content'].strip()
        assert not reply['choices'][0]['message'].get('reasoning_content')
    last=json.loads((directory/'q2/prefix-probe-3-after.json').read_bytes())
    assert last['scheduler']['reasoning_tokens']==0 and last['scheduler']['failed']==0
    assert last['scheduler']['executor']['mtp_drafted_tokens']==366
    assert last['throughput']['cached_tokens']==0
    build=H.parent/'q2-ar-prefill-recovery-20261019/r790-mtp-matrix-views-normal-build-r2'
    verified=json.loads((build/'verification.json').read_bytes())
    assert verified['passed']and verified['external_passed']and verified['artifact_hashes_verified']==7370
    bp=json.loads((build/'masked-build-plan.json').read_bytes())
    br=json.loads((build/bp['label']/'workspace/build-receipt.json').read_bytes())
    assert br['passed']and br['actual_CTests']==4 and br['all39_GPU_images_exact']
    assert br['numerical_TUs_compiled']==0 and br['strict_parent_catalog_validation_preserved']
    draft=json.loads((H/'plan-draft.json').read_bytes())
    assert sha(build/bp['label']/'workspace/build/model/synapse-lie-server')==draft['server_sha256']
    return verification,expected


def main():
    assert not (H/'window-plan.json').exists(),'A frozen plan already exists; do not overwrite'
    verification,want=readiness()
    checked=json.loads((H/'host-controls.json').read_bytes())
    assert checked['passed']is True
    for name,digest in checked['source_sha256'].items():assert sha(H/name)==digest,name
    p=json.loads((H/'plan-draft.json').read_bytes())
    for name,path in p['local_inputs'].items():assert sha(ROOT/path)==p['staged_sha256'][name],name
    previous=json.loads((PRIOR/'window-plan.json').read_bytes())
    remote=r'''import hashlib,json
from pathlib import Path
p=PRIOR_PLAN;verified=VERIFIED;root=Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/p['label']
sha=lambda path:hashlib.sha256(Path(path).read_bytes()).hexdigest()
assert Path('/proc/sys/kernel/random/boot_id').read_text().strip()==p['boot_id']
assert sha(root/'plan.json')==WANT
assert sha(root/'strong-closure.json')==verified['strong_sha256']
assert sha(root/'release.json')==verified['release_sha256']
assert not list(Path('/sys/class/kfd/kfd/proc').iterdir()),'Device is occupied'
raw=Path(p['registry_path']).read_bytes();tail=json.loads(raw.splitlines()[-1])
assert tail['event']=='window_release' and tail['label']==p['label']
assert tail['receipt_sha256']==verified['release_sha256'] and tail['strong_closure_sha256']==verified['strong_sha256']
for asset in p['model_assets'].values():
 s=Path(asset['path']).stat()
 assert dict(device=s.st_dev,inode=s.st_ino,bytes=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)==asset['stat']
print(json.dumps(dict(passed=True,previous_registry_sha256=hashlib.sha256(raw).hexdigest(),previous_registry_event=tail,
 previous_strong_path=str(root/'strong-closure.json'),previous_strong_sha256=verified['strong_sha256'],
 model_metadata_unchanged=True,empty_KFD=True,no_stage_or_GPU_work=True)))
'''.replace('PRIOR_PLAN',repr(previous)).replace('VERIFIED',repr(verification)).replace('WANT',repr(want))
    command=['ssh','-F','/dev/null','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','StrictHostKeyChecking=yes',
        'paperboy@192.168.5.157','env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
    result=subprocess.run(command,input=remote.encode(),capture_output=True,timeout=60)
    (H/'fresh-predecessor.json').write_bytes(result.stdout)
    (H/'fresh-predecessor.stderr').write_bytes(result.stderr)
    (H/'fresh-predecessor-exit.json').write_text(json.dumps(dict(actual_exit_code=result.returncode,GPU_used=False))+'\n')
    assert result.returncode==0,result.stderr.decode(errors='replace')
    fresh=json.loads(result.stdout);assert fresh['passed']
    for key in ('previous_registry_sha256','previous_registry_event','previous_strong_path','previous_strong_sha256'):p[key]=fresh[key]
    p['predecessor_state']='R791 failed only its own below-threshold prefix-cache admission guard: four MTP requests succeeded, server exited0, zero tasks attempted; exact failure and272hashes retained, external retirement passed. Reuses R790 qualified corrected host server, four CTests, all39 R757 images exact and7370hashes; no recompilation. Runtime repeats all live gates.'
    p['local_validation']={'host-controls.json':sha(H/'host-controls.json'),'freeze-r791-release.py':sha(H/'freeze-r791-release.py')}
    raw=(json.dumps(p,sort_keys=True,indent=2)+'\n').encode()
    with (H/'window-plan.json').open('xb')as output:output.write(raw)
    digest=hashlib.sha256(raw).hexdigest()
    with (H/'window-plan.sha256').open('x')as output:output.write(digest+'\n')
    print(json.dumps(dict(frozen=True,plan_sha256=digest,label=p['label'],GPU_admitted=False,future_grant=False)))


if __name__=='__main__':main()
