# SPDX-License-Identifier: MIT
"""Freeze this one successor only after collected R785 closure is verified."""
import hashlib
import json
from pathlib import Path
import subprocess

H=Path(__file__).resolve().parent
ROOT=H.parents[1]
PRIOR=H.parent/'q2-ar-prefill-recovery-20261019/r790-mtp-matrix-views-normal-build-r2'


def sha(path):
    with path.open('rb')as source:return hashlib.file_digest(source,'sha256').hexdigest()


def readiness():
    verification=json.loads((PRIOR/'verification.json').read_bytes())
    expected=(PRIOR/'masked-build-plan.sha256').read_text().strip()
    assert verification['passed']is True and verification['external_passed']is True
    assert sha(PRIOR/'masked-build-plan.json')==expected
    plan=json.loads((PRIOR/'masked-build-plan.json').read_bytes())
    directory=PRIOR/plan['label']
    receipt=json.loads((directory/'workspace/build-receipt.json').read_bytes())
    assert receipt['passed']and receipt['actual_CTests']==4 and receipt['all39_GPU_images_exact']
    assert receipt['numerical_TUs_compiled']==0 and receipt['strict_parent_catalog_validation_preserved']
    assert sha(directory/'strong-closure.json')==verification['strong_sha256']
    assert sha(directory/'release.json')==verification['release_sha256']
    assert json.loads((PRIOR/'external-check.json').read_bytes())['passed']is True
    assert verification['artifact_hashes_verified']==7370
    return verification,expected


def main():
    assert not (H/'window-plan.json').exists(),'A frozen plan already exists; do not overwrite'
    verification,want=readiness()
    checked=json.loads((H/'host-controls.json').read_bytes())
    assert checked['passed']is True
    for name,digest in checked['source_sha256'].items():assert sha(H/name)==digest,name
    p=json.loads((H/'plan-draft.json').read_bytes())
    for name,path in p['local_inputs'].items():assert sha(ROOT/path)==p['staged_sha256'][name],name
    previous=json.loads((PRIOR/'masked-build-plan.json').read_bytes())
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
    p['predecessor_state']='R790 complete source/host build, four normal+sanitized CTests, all39 R757 images exact,7370collected hashes and independent external retirement verified. Runtime repeats all live gates; no prior task failure overwritten.'
    p['local_validation']={'host-controls.json':sha(H/'host-controls.json')}
    raw=(json.dumps(p,sort_keys=True,indent=2)+'\n').encode()
    with (H/'window-plan.json').open('xb')as output:output.write(raw)
    digest=hashlib.sha256(raw).hexdigest()
    with (H/'window-plan.sha256').open('x')as output:output.write(digest+'\n')
    print(json.dumps(dict(frozen=True,plan_sha256=digest,label=p['label'],GPU_admitted=False,future_grant=False)))


if __name__=='__main__':main()
