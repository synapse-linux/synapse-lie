# SPDX-License-Identifier: MIT
"""Verify actual closed GPU evidence and all samples, not a preparation claim."""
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
p=read(H/'window-plan.json');r=H/p['label'];v=read(H/'verification.json')
result=read(H/'result.json');saved=read(r/'independent-review.json')
strong=read(r/'strong-closure.json');replay=read(H/'remote-full-array-replay.json')
assert v['passed'] and v['external_passed'] and v['actual_launch_exit']==0
assert result['actual_GPU_test'] and not result['actual_model_test']
assert result['decision']['candidate_private_OFF'] and not result['normal_default_changed']
assert replay['identical_to_frozen_review'] and replay['artifact_hashes_verified']==strong['artifact_hashes']
local=0
for name,want in strong['artifact_hashes'].items():
    if name=='operand-buffer/arrays.bin.gz':
        assert result['raw_archive']['sha256']==want
    else:
        assert sha(r/name)==want,name;local+=1
assert local==32 and len(strong['artifact_hashes'])==33
for group in ('source_sha256','analysis_source_sha256'):
    for name,want in p[group].items():assert sha(R/name)==want,name
samples=list(csv.DictReader((D/'HC-DOWN-BUFFER-COMPONENT-R626-SAMPLES.csv').open()))
assert len(samples)==14
for row,point in zip(samples,saved['component']['timing']['pairs'],strict=True):
    assert int(row['round'])==point['timing_round'] and row['warmup']==str(point['warmup'])
    assert int(row['first'])==point['first'] and int(row['calls_per_event'])==48
    assert float(row['parent_event_ms'])==point['parent_ms']
    assert float(row['candidate_event_ms'])==point['fused_ms']
    if not point['warmup']:assert point['fused_ms']>point['parent_ms']
measured=[x for x in samples if x['warmup']=='False'];assert len(measured)==12
assert sum(float(x['parent_event_ms']) for x in measured)/(12*48)==result['parent_ms_per_call']
assert sum(float(x['candidate_event_ms']) for x in measured)/(12*48)==result['candidate_ms_per_call']
assert result['complete_array_pairs']==120 and result['FP64_witnesses']==216
inventory=read(H/'retained-result-inventory.json')
for x in inventory['artifacts']:
    raw=(R/x['retained']).read_bytes()
    if x['retained'].endswith('.raw.json'):raw=base64.b64decode(json.loads(raw)['base64'])
    assert hashlib.sha256(raw).hexdigest()==x['sha256'] and raw==(R/x['original']).read_bytes()
links=0
for path in (D/'HC-DOWN-BUFFER-QUALIFIER-R626.md',D/'HC-DOWN-BUFFER-PREPARATION-R625.md',D/'LATEST-EXPERIMENT-TESTS.md',R/'README.md',R/'docs/PROGRESS.md'):
    text=path.read_text()
    if path.name=='PROGRESS.md':text=text.split('\n## ',1)[0]
    for target in re.findall(r'\]\(([^)]+)\)',text):
        if '://' in target or target.startswith('#'):continue
        assert (path.parent/target.split('#')[0]).exists(),(str(path),target)
        links+=1
state=read(H.parent/'CURRENT.json')
assert state['active_runtime'] is None and state['latest_release']['label']==p['label']
assert state['normal_delivery_pending']['candidate'].startswith('R623 ')
assert state['selected'].startswith('R584 ') and not state['goal_complete']
out=dict(passed=True,actual_GPU_test_verified=True,all14_timing_pairs_verified=True,
    complete_array_pairs=120,FP64_witnesses=216,actual_artifact_hashes=33,
    exact_retained_artifacts=len(inventory['artifacts']),links_checked=links,
    timing_negative_private_OFF=True,normal_R623_positive_preserved=True,
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'])
(H/'result-publication-check.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out))
