# SPDX-License-Identifier: MIT
"""Replay every saved SSM array and exact frozen review on CPU after release."""
import hashlib,importlib.util,json,os,time
from pathlib import Path
H=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    assert all(os.environ.get(k)=='-1'for k in ('HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES'))
    v=read(H/'verification.json');assert v['passed']and v['external_passed']and v['complete_operator_outputs_collected']
    p=read(H/'window-plan.json');r=H/p['label'];strong=read(r/'strong-closure.json')
    assert sha(r/'plan.json')==sha(H/'window-plan.json')==strong['plan_sha256']
    assert len(strong['artifact_hashes'])==v['artifact_hashes_verified']
    for name,want in strong['artifact_hashes'].items():assert sha(r/name)==want,name
    started=time.monotonic()
    s=importlib.util.spec_from_file_location('saved_SSM_review',r/'review.py')
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
    result=m.check(r,sha(r/'plan.json'));assert result==read(r/'independent-review.json')
    q=result['case_results']['numerical']
    assert q['exact_bits']and q['full_array_pairs']==22 and q['fp64_witness_pairs']==44
    assert q['graph_replays']==3 and q['timed_complete_array_comparisons']==48
    for name,want in strong['artifact_hashes'].items():assert sha(r/name)==want,name
    out=dict(passed=True,identical_to_frozen_review=True,full_array_pairs=22,
        fp64_witness_pairs=44,graph_replays=3,timed_complete_array_comparisons=48,
        input_artifact_hashes_reverified=len(strong['artifact_hashes']),
        array_archive_sha256=sha(r/'numerical/arrays.bin.gz'),
        independent_review_sha256=sha(r/'independent-review.json'),
        elapsed_seconds=time.monotonic()-started,GPU_used=False,model_inference=False,new_GPU_work=False,future_grant=False)
    with(H/'local-full-array-replay.json').open('x')as f:json.dump(out,f,indent=2);f.write('\n')
    print(json.dumps(out))


if __name__=='__main__':main()
