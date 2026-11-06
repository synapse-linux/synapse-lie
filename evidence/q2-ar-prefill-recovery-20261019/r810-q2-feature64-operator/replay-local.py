# SPDX-License-Identifier: MIT
"""Replay every saved synthetic output and frozen review on CPU; never run GPU."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

H=Path(__file__).resolve().parent


def read(path):return json.loads(Path(path).read_bytes())


def sha(path):
    with Path(path).open('rb')as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def main():
    assert all(os.environ.get(k)=='-1' for k in ['HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'])
    verified=read(H/'verification.json')
    assert verified['complete_operator_outputs_collected']and verified['external_passed']
    plan=read(H/'window-plan.json');root=H/plan['label'];want=sha(H/'window-plan.json')
    strong=read(root/'strong-closure.json')
    assert sha(root/'plan.json')==strong['plan_sha256']==want
    assert len(strong['artifact_hashes'])==verified['artifact_hashes_verified']
    for name,pin in strong['artifact_hashes'].items():assert sha(root/name)==pin,name
    assert verified['passed']and strong['passed'],'Keep original failure; no automatic success replay'
    before=time.monotonic()
    spec=importlib.util.spec_from_file_location('frozen_complete_Q2_review',root/'review.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    actual=module.check(root,want)
    original=read(root/'independent-review.json')
    assert actual==original,'Local full-array/FP64/graph/loaded-image review differs'
    case=actual['case_results']['numerical']
    assert case['compared_bytes_per_arm']==1903382658 and case['full_array_pairs']==33 and case['fp64_witnesses']==1056
    result=dict(passed=True,identical_to_frozen_review=True,full_array_pairs=33,fp64_witnesses=1056,
        compared_bytes_per_arm=case['compared_bytes_per_arm'],archive_sha256=sha(root/'numerical/arrays.bin.gz'),
        independent_review_sha256=sha(root/'independent-review.json'),input_artifact_hashes_reverified=len(strong['artifact_hashes']),
        elapsed_seconds=time.monotonic()-before,GPU_used=False,model_inference=False,new_GPU_work=False,future_grant=False)
    with (H/'local-full-array-replay.json').open('x')as stream:json.dump(result,stream,indent=2);stream.write('\n')
    print(json.dumps(result))


if __name__=='__main__':main()
