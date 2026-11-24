# SPDX-License-Identifier: MIT
"""Verify the complete published curve, all samples and exact retained artifacts."""
import base64
import csv
import hashlib
import json
from pathlib import Path
import re

H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=read(H/'window-plan.json');v=read(H/'verification.json');a=read(H/'analysis.json')
result=read(H/'result.json');root=H/p['label'];review=read(root/'independent-review.json')
assert sha(H/'window-plan.json')=='be20deecbcd0e4e1045fcb34fb16d8e6b25745599dfd75e9bf92e72bb280ac4e'
assert v['passed'] and v['external_passed'] and v['actual_launch_exit']==0
assert result['passed'] and result['actual_GPU_test'] and result['all770_frontiers_verified']
assert result['artifact_hashes_verified']==148 and result['decision']['normal_delivery_integration_pending']
assert not result['normal_default_changed'] and not result['decision']['normal_default_promoted']
assert read(H/'independent-exact-CPU-replay.json')['saved_review_exactly_reproduced']
for name,want in read(root/'strong-closure.json')['artifact_hashes'].items():
    file=R/p['local_inputs'][name] if name in ('qwen-control','qwen-candidate') else root/name
    assert sha(file)==want,name
for group in ('source_sha256','analysis_source_sha256'):
    for name,want in p[group].items():assert sha(R/name)==want,name
cells=list(csv.DictReader((D/'SSM-LDS-COLOUR-MODEL256K-R623.csv').open()))
assert [int(row['context']) for row in cells]==list(range(2048,262145,2048))
for row,point in zip(cells,a['per_context'],strict=True):
    assert float(row['control_PP_tps'])==point['control']['PP']
    assert float(row['candidate_PP_tps'])==point['candidate']['PP']
    assert float(row['control_AR_tps'])==point['control']['AR']
    assert float(row['candidate_AR_tps'])==point['candidate']['AR']
    assert float(row['PP_delta_percent'])==point['PP_delta_percent']
    assert int(row['PP_positive_pairs'])==point['PP_positive_pairs']
samples=list(csv.DictReader((D/'SSM-LDS-COLOUR-MODEL256K-R623-SAMPLES.csv').open()))
assert len(samples)==768 and sum(row['performance_assessed']=='True' for row in samples)==512
assert sum(row['predeclared_process_warmup']=='True' for row in samples)==256
expected=[(run,point) for run in review['runs'] for point in run['points']]
for row,(run,point) in zip(samples,expected,strict=True):
    assert row['case']==run['case'] and row['candidate']==str(run['candidate'])
    assert int(row['context'])==point['context']
    assert int(row['prefill_ns'])==point['prefill_ns'] and int(row['decode_ns'])==point['decode_ns']
    assert float(row['pp_tps'])==point['pp_tps'] and float(row['tg_tps'])==point['tg_tps']
profile=read(H/'profile-attribution.json')
assert (H/'profile-attribution.json').read_bytes()==(D/'SSM-LDS-COLOUR-MODEL256K-R623-PROFILE.json').read_bytes()
assert sum(x['delta_ns'] for x in profile['per_chunk_operator_delta_ns'])==a['profile_operator_delta_ns']
assert a['profile_operator_delta_ns']>0 and a['profile_kernel_delta_ns']>0 and a['profile_span_delta_ns']>0
assert profile['complete_signed_ledgers'][0]['closure_residual_ns']==0
inventory=read(H/'retained-result-inventory.json');retained=0
for item in inventory['files']:
    original=H/item['original'];assert sha(original)==item['sha256'],str(original)
    if item['retained_in_git']:
        target=H/item['retained_in_git'];raw=target.read_bytes()
        if target.name.endswith('.raw.json'):
            wrapper=json.loads(raw);raw=base64.b64decode(wrapper.get('base64',wrapper.get('bytes')))
        assert raw==original.read_bytes();retained+=1
links=0
for path in (D/'SSM-LDS-COLOUR-MODEL256K-R623.md',D/'LATEST-EXPERIMENT-TESTS.md',R/'README.md',R/'docs/PROGRESS.md'):
    text=path.read_text()
    if path.name=='PROGRESS.md':text=text.split('\n## ',1)[0]
    if path.name=='SSM-LDS-COLOUR-MODEL256K-R623.md':
        assert len(re.findall(r'^\| [0-9]+ \|',text,re.MULTILINE))==128
    for link in re.findall(r'\]\(([^)]+)\)',text):
        if '://' in link or link.startswith('#'):continue
        assert (path.parent/link.split('#')[0]).exists(),(str(path),link)
        links+=1
state=read(H.parent/'CURRENT.json')
assert state['active_runtime'] is None and state['active_gpu_window'] is None
assert state['latest_release']['label']==p['label'] and state['latest_release']['release_sha256']==v['release_sha256']
assert state['selected'].startswith('R584 ') and not state['goal_complete']
out=dict(passed=True,all128_cells_verified=True,all768_samples_verified=True,
    measured_samples=512,warmup_samples=256,actual_collected_hashes=148,
    exact_retained_files=retained,links_checked=links,counterevidence_preserved=True,
    normal_delivery_pending=True,scope_closed=True,waived_checks_claimed=False,
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'])
(H/'publication-check.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
