# SPDX-License-Identifier: MIT
"""Verify measured normal delivery, exact retained data and selected artifacts."""
import base64
import csv
import hashlib
import json
from pathlib import Path
import re

H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');v=read(H/'verification.json');result=read(H/'result.json')
assert sha(H/'window-plan.json')=='63868742e1dcac8d9a9a713563582cd013040d48f49632929db74267978a428d'
assert v['passed'] and v['external_passed'] and v['actual_launch_exit']==0
root=H/p['label'];strong=read(root/'strong-closure.json');release=read(root/'release.json')
saved=read(root/'independent-review.json');replay=read(H/'independent-exact-CPU-replay.json')
assert strong['passed'] and release['passed'] and saved['passed']
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']
assert strong['commands']==[dict(case=name,index=i,actual_exit_code=0) for i,name in enumerate(p['cases'])]
assert strong['independent_review_exit_code']==0
assert replay['saved_review_exactly_reproduced'] and replay['saved_artifact_hashes_reverified_after_replay']
assert replay['artifact_hashes_verified']==len(strong['artifact_hashes'])==148
for name,want in strong['artifact_hashes'].items():
    target=R/p['local_inputs'][name] if name in ('qwen-control','qwen-candidate') else root/name
    assert sha(target)==want,name
for group in ('source_sha256','analysis_source_sha256'):
    for name,want in p[group].items():assert sha(R/name)==want,name
assert sha(root/'review.py')==p['staged_sha256']['review.py']==strong['artifact_hashes']['review.py']
assert result['all26_input_output_frontiers_verified'] and result['all24_unprofiled_full128_ID_outputs_verified']
assert result['actual_normal_candidate_projection_calls']==result['actual_control_projection_calls']==144
assert saved['actual_lds_layout_ssm_launches_verified'] and saved['unchanged_other_dispatch_geometry_verified']
assert saved['profiles'][0]['decode_counts']==saved['profiles'][1]['decode_counts']
assert result['private_overrides_OFF_both_arms'] and p['variant_environment_by_arm']=={'OFF':'0','ON':'0'}
cells=list(csv.DictReader((D/'SSM-LDS-LAYOUT-NORMAL-DELIVERY-R628.csv').open()))
assert [int(x['context']) for x in cells]==[2048,4096,6144,8192]
for row,point in zip(cells,saved['points'],strict=True):
    for arm in ('control','candidate'):
        for phase in ('PP','AR'):assert float(row[arm+'_'+phase+'_tps'])==point[arm][phase]
    assert float(row['PP_delta_percent'])==point['PP_delta_percent']
    assert int(row['PP_positive_pairs'])==point['PP_positive_pairs']==2
samples=list(csv.DictReader((D/'SSM-LDS-LAYOUT-NORMAL-DELIVERY-R628-SAMPLES.csv').open()))
expected=[(run,point) for run in saved['runs'] for point in run['points']]
assert len(samples)==24 and sum(x['performance_assessed']=='True' for x in samples)==16
for row,(run,point) in zip(samples,expected,strict=True):
    assert row['case']==run['case'] and row['candidate']==str(run['candidate'])
    assert int(row['context'])==point['context']
    assert int(row['prefill_ns'])==point['prefill_ns'] and int(row['decode_ns'])==point['decode_ns']
for phase,key,tokens in [('PP','prefill_ns',2048),('AR','decode_ns',128)]:
    for arm,flag in [('control','False'),('candidate','True')]:
        rows=[x for x in samples if x['performance_assessed']=='True' and x['candidate']==flag]
        assert len(rows)==8
        measured=8*tokens*1e9/sum(int(x[key]) for x in rows)
        assert measured==result['aggregate'][phase][arm+'_tps']
assert (D/'SSM-LDS-LAYOUT-NORMAL-DELIVERY-R628-PROFILE.json').read_bytes()==(H/'profile-attribution.json').read_bytes()
assert saved['profile_ledgers'][0]['closure_residual_ns']==0
assert result['decision']['normal8K_all8_observed_PP_pairs_positive']
assert not result['decision']['fresh_normal_256K_curve']
assert result['decision']['accepted_same_body_model_envelope_through']==262144
receipt=R/'docs/development/validation/qwen-ssm-lds-layout-normal-delivery-r628-2026-10-30.json'
assert receipt.read_bytes()==(H/'result.json').read_bytes()
for name,want in result['performance_files_sha256'].items():assert sha(R/name)==want,name
inventory=read(H/'retained-result-inventory.json');retained=0
for item in inventory['files']:
    original=H/item['original'];assert sha(original)==item['sha256'],str(original)
    if item['retained_in_git']:
        target=H/item['retained_in_git'];raw=target.read_bytes()
        if target.name.endswith('.raw.json'):
            wrapper=json.loads(raw);raw=base64.b64decode(wrapper.get('base64',wrapper.get('bytes')))
        assert raw==original.read_bytes();retained+=1
assert sha(H/'collected.tar.zst')==result['large_raw_evidence']['sha256']
links=0
for file in (D/'SSM-LDS-LAYOUT-NORMAL-DELIVERY-R628.md',D/'LATEST-EXPERIMENT-TESTS.md',R/'README.md',R/'docs/PROGRESS.md'):
    text=file.read_text()
    if file.name=='PROGRESS.md':text=text.split('\n## ',1)[0]
    for target in re.findall(r'\]\(([^)]+)\)',text):
        if '://' in target or target.startswith('#'):continue
        assert (file.parent/target.split('#')[0]).exists(),(file,target)
        links+=1
state=read(H.parent/'CURRENT.json')
assert state['active_runtime'] is None and state['active_gpu_window'] is None
assert not state['owned_gpu_work_remaining'] and state['normal_delivery_pending'] is None
assert state['latest_release']['label']==p['label'] and state['latest_release']['release_sha256']==v['release_sha256']
assert state['selected_build']==result['selected_build']=='build/q2-ssm-lds-layout-normal-r627'
assert state['r628']['receipt_sha256']==sha(receipt)
assert state['normal_delivery']['actual_normal_GPU_launch_verified']
for role,pin in result['binaries'].items():
    assert sha(R/pin['path'])==pin['sha256']
    assert state['selected_normal_build']['binaries'][role]==pin
assert not result['goal_complete'] and not state['goal_complete']
out=dict(passed=True,actual_normal_model_delivery_verified=True,all4_contexts_and24samples_verified=True,
    actual_collected_hashes=148,exact_retained_files=retained,links_checked=links,
    selected_build=state['selected_build'],small_positive_admitted=True,AR_dispatch_unchanged=True,
    normal_full256K_rerun_claimed=False,scope_closed=True,waived_checks_claimed=False,
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'])
(H/'publication-check.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
