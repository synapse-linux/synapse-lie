# SPDX-License-Identifier: MIT
"""Reconcile actual link, CTests, exact image identities and external retirement."""
import hashlib
import json
from pathlib import Path

H=Path(__file__).resolve().parent
R=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    assert not (H/'final-checks.json').exists()
    plan=read(H/'masked-build-plan.json');root=H/plan['label']
    strong=read(root/'strong-closure.json');release=read(root/'release.json')
    verified=read(H/'verification.json');external=read(H/'external-check.json')
    review=read(root/'independent-review.json');receipt=read(root/'workspace/build/build-receipt.json')
    assert strong['passed']and release['passed']and verified['passed']and review['passed']
    assert verified['external_passed']and read(H/'external-check-exit.json')['actual_exit_code']==0
    assert len(strong['artifact_hashes'])==verified['artifact_hashes_verified']==655
    for name,pin in strong['artifact_hashes'].items():assert sha(root/name)==pin,name
    assert sha(root/'strong-closure.json')==verified['strong_sha256']==release['strong_closure_sha256']
    assert sha(root/'release.json')==verified['release_sha256']==external['release_sha256']
    assert sha(root/'plan.json')==sha(H/'masked-build-plan.json')==strong['plan_sha256']==release['plan_sha256']
    assert receipt['actual_CTests']==7 and receipt['actual_compile_units']==22
    assert receipt['new_numerical_compilations']==0 and receipt['GPU_used']is False
    assert review['actual_CTests']==7 and review['actual_compile_units']==22
    assert len(receipt['exact_linked_images'])==3 and not receipt['sentinel_linked']
    assert len(external['scans'])==2 and all(not v['owned_pids']and not v['kfd']and
        not any(v['groups'].values())for v in external['scans'])
    assert external['boot_matches']and external['receipts_match']and external['model_metadata_unchanged']
    binary=root/'workspace'/receipt['binary']['path']
    assert sha(binary)==receipt['binary']['sha256']and binary.stat().st_size==receipt['binary']['bytes']
    peaks={}
    for name in ['build.observations.json','review.observations.json']:
        for observation in read(root/name):
            for key,value in observation['sensors'].items():
                if key.startswith(('k10temp/','amdgpu/'))and'temp'in key and key.endswith('_input'):
                    peaks[key]=max(peaks.get(key,-float('inf')),value/1000)
    result=dict(passed=True,label=plan['label'],plan_sha256=sha(H/'masked-build-plan.json'),
        strong_sha256=verified['strong_sha256'],release_sha256=verified['release_sha256'],
        released_at=release['released_at'],artifact_hashes_verified=655,actual_CTests=7,
        actual_compile_units=22,new_numerical_compilations=0,
        exact_linked_images=receipt['exact_linked_images'],binary=receipt['binary'],
        observed_peak_c=peaks,external_retirement_passed=True,GPU_used=False,
        numerical_GPU_qualified=False,performance_measured=False,normal_selected='R757',
        keeper=None,server=None,active_commands=[],owned_GPU_work_remaining=False,future_grant=False)
    (H/'final-checks.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items()if k not in ['exact_linked_images','binary']}))


if __name__=='__main__':main()
