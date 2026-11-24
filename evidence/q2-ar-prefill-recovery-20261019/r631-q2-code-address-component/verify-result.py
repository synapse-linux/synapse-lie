# SPDX-License-Identifier: MIT
"""Recompute the actual timings and verify every closure/replay/data binding."""
import base64,csv,hashlib,json,math,re
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json')
q=read(root/'independent-review.json');strong=read(root/'strong-closure.json');release=read(root/'release.json')
replay=read(H/'independent-exact-CPU-replay.json');result=read(H/'result.json')
assert sha(H/'window-plan.json')=='a1afaa7ae46a44b78ea79a6c18ddf4b1592815839f629d0ad514e027c5b76a6f'
assert v['passed']and v['external_passed']and q['passed']and strong['passed']and release['passed']
assert not v['exact_independent_CPU_replay_pending']and v['actual_independent_CPU_replay_exit']==0
assert strong['commands']==[dict(case=c,index=i,actual_exit_code=0)for i,c in enumerate(p['cases'])]
assert strong['independent_review_exit_code']==0
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']
assert sha(root/'independent-review.json')==strong['independent_review_sha256']
assert replay['passed']and replay['actual_CPU_replay']and not replay['GPU_used']
assert replay['saved_review_exactly_reproduced']and replay['saved_artifact_hashes_reverified_after_replay']
assert replay['all_artifact_hashes']==strong['artifact_hashes']and replay['full_array_cpu_replay']==q
assert len(strong['artifact_hashes'])==replay['artifact_hashes_verified']==v['artifact_hashes_verified']==62
for name,want in strong['artifact_hashes'].items():
    if Path(name).name=='arrays.bin.gz':assert not(root/name).exists()
    else:assert sha(root/name)==want,name
for group in ('source_sha256','analysis_source_sha256'):
    for name,want in p[group].items():assert sha(R/name)==want,name
assert sha(H/'window-runner.py')==p['runner_source_sha256']
assert sha(H/'external-check.py')==p['external_checker_sha256']==v['external_checker_sha256']
external=read(H/'external-check.json');assert external['passed']and len(external['scans'])==2
assert all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in external['scans'])
assert external['release_sha256']==v['release_sha256']
driver=read(H/'actual-window-driver-result.json')
assert driver['actual_child_exit_code']==0 and driver['error']is None and not driver['timeout']
assert read(H/'replay-exit.json')['actual_exit_code']==read(H/'collection-exit.json')['actual_exit_code']==0
assert sha(H/'collected.tar.gz')==v['archive_sha256']
assert q['complete_array_pairs']==66 and q['fp64_witnesses']==2112 and q['changed_input_graph_replays']==6
assert q['complete_loaded_image_roles']==4 and q['graph_dependency_edges']==2
expected=[]
for component in q['components']:
    assert component['full_array_pairs']==33 and component['compared_bytes_per_arm']==1903382658
    assert component['graph_dependency_edges']==1 and component['full_loaded_storage_exact']
    for pattern,timing in component['timing'].items():
        assert len(timing['samples'])==8
        samples=[x for x in timing['samples']if not x['warmup']]
        assert len(samples)==6
        assert timing['native_ms']==sum(x['native_ms']for x in samples)/6
        assert timing['candidate_ms']==sum(x['candidate_ms']for x in samples)/6
        assert timing['latency_delta_percent']==100*(timing['candidate_ms']/timing['native_ms']-1)
        assert timing['favorable_pairs']==sum(x['candidate_ms']<x['native_ms']for x in samples)
        for order,row in timing['order_strata'].items():
            group=[x for x in samples if x['order']==order];assert len(group)==3
            assert row['native_ms']==sum(x['native_ms']for x in group)/3
            assert row['candidate_ms']==sum(x['candidate_ms']for x in group)/3
        for sample in timing['samples']:
            expected.append((component,pattern,sample))
assert len(expected)==32
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
with(D/'Q2-CODE-ADDRESS-COMPONENT-R631-SAMPLES.csv').open()as f:rows=list(csv.DictReader(f))
assert len(rows)==32 and sum(x['warmup']=='True'for x in rows)==8
for row,(component,pattern,sample)in zip(rows,expected,strict=True):
    assert row['operator']==component['operator']and row['reference']==component['reference']
    assert float(row['control_ms'])==sample['native_ms']and float(row['candidate_ms'])==sample['candidate_ms']
    assert row['order']==sample['order']and row['warmup']==str(sample['warmup'])
receipt=R/'docs/development/validation/qwen-q2-code-address-component-r631-2026-10-30.json'
assert receipt.read_bytes()==(H/'result.json').read_bytes()
for name,want in result['performance_files_sha256'].items():assert sha(R/name)==want,name
assert result['verification_sha256']==sha(H/'verification.json')
assert result['replay_sha256']==sha(H/'independent-exact-CPU-replay.json')
assert not result['normal_default_changed']and not result['model_performance_measured']
assert result['decision']['minimum_gain_threshold']is None
failure=read(H/'initial-freeze-reader-failure.json');assert failure['actual_exit_code']==1
assert read(H/failure['thermal'])['child_exit_code']==1
for source in failure['sources'].values():assert hashlib.sha256(base64.b64decode(source['source_base64'])).hexdigest()==source['sha256']
state=read(H.parent/'CURRENT.json')
assert state['latest_release']['label']==p['label']and state['latest_release']['release_sha256']==v['release_sha256']
assert state['selected_build']==result['selected_build']=='build/q2-ssm-lds-layout-normal-r627'
assert state['active_gpu_window']is None and state['active_runtime']is None and not state['owned_gpu_work_remaining']
assert state['r631']['receipt_sha256']==sha(receipt)
links=0
for file in (D/'Q2-CODE-ADDRESS-COMPONENT-R631.md',D/'LATEST-EXPERIMENT-TESTS.md',R/'README.md',R/'docs/PROGRESS.md'):
    text=file.read_text()
    if file.name=='PROGRESS.md':text=text.split('\n## ',1)[0]
    for target in re.findall(r'\]\(([^)]+)\)',text):
        if '://'in target or target.startswith('#'):continue
        assert(file.parent/target.split('#')[0]).exists(),(file,target)
        links+=1
out=dict(passed=True,actual_GPU_component_qualified=True,full_array_pairs=66,FP64_witnesses=2112,
    artifact_hashes_verified=62,exact_CPU_replay=True,all32_timing_pairs_recomputed=True,
    order_interactions_retained=True,initial_CPU_failure_preserved=True,
    normal_default_changed=False,model_PP_TG_claimed=False,links_checked=links,
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'])
(H/'publication-check.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
