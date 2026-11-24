# SPDX-License-Identifier: MIT
"""Independently reconcile published cells/samples with the saved raw log."""
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import mean

H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
receipt_path=R/'docs/development/validation/qwen-attention-wave-staging-component-r639-2026-10-31.json'
receipt=read(receipt_path);plan=read(H/'window-plan.json');run=H/plan['label']
assert receipt['passed']and receipt['actual_GPU_launch_proven']
assert not receipt['model_performance_assessed']and not receipt['production_default_changed']
assert receipt['plan_sha256']==sha(H/'window-plan.json')
for group in('source_sha256','evidence_sha256','report_sha256'):
    for name,wanted in receipt[group].items():assert sha(R/name)==wanted,name
strong=read(run/'strong-closure.json')
assert len(strong['artifact_hashes'])==30
for name,wanted in strong['artifact_hashes'].items():assert sha(run/name)==wanted,name
assert sha(run/'strong-closure.json')==receipt['strong_sha256']
assert sha(run/'release.json')==receipt['release_sha256']
raw=[json.loads(line)for line in(run/'fixture.stdout.jsonl').read_text().splitlines()]
timing=[x for x in raw if x['event']=='timing'];assert len(timing)==96
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
samples=list(csv.DictReader((D/'ATTENTION-WAVE-STAGING-R639-SAMPLES.csv').open(newline='')))
assert len(samples)==96
for original,published in zip(timing,samples,strict=True):
    for key in('index','sample','arm'):assert int(published[key])==original[key]
    assert published['warmup']==str(original['warmup'])
    for key in('hip_ms','wall_ms'):assert float(published[key])==original[key]
report=(D/'ATTENTION-WAVE-STAGING-R639.md').read_text()
for row in receipt['timing_cells']:
    samples=[x for x in timing if x['index']==row['index']and not x['warmup']]
    parent=[x['hip_ms']for x in samples if x['arm']==4]
    candidate=[x['hip_ms']for x in samples if x['arm']==1]
    assert len(parent)==len(candidate)==4
    assert row['parent_ms']==mean(parent)and row['candidate_ms']==mean(candidate)
    assert row['latency_delta_percent']==(mean(candidate)/mean(parent)-1)*100
    for order,indices in [('AB',(4,8)),('BA',(6,10))]:
        wanted=[]
        for first in indices:
            pair=[x for x in samples if x['sample']in(first,first+1)]
            assert len(pair)==2
            wanted.append({x['arm']:x['hip_ms']for x in pair})
        delta=(mean(x[1]for x in wanted)/mean(x[4]for x in wanted)-1)*100
        assert row['orders'][order]==delta
    line=f"| {row['depth']} | {row['mask']} | {row['parent_ms']:.6f} | {row['candidate_ms']:.6f} | {row['latency_delta_percent']:+.6f}% | {row['orders']['AB']:+.6f}% | {row['orders']['BA']:+.6f}% | {row['candidate_faster_pairs']}/4 |"
    assert line in report
for path in(D/'ATTENTION-WAVE-STAGING-R639.md',D/'LATEST-EXPERIMENT-TESTS.md'):
    for target in re.findall(r'\]\(([^)]+)\)',path.read_text()):
        if '://'not in target and not target.startswith('#'):assert(path.parent/target.split('#')[0]).exists(),target
current=read(H.parent/'CURRENT.json')
assert current['latest_release']['release_sha256']==receipt['release_sha256']
assert current['r639']['receipt_sha256']==sha(receipt_path)
assert current['active_runtime']is None and current['active_gpu_window']is None
assert current['selected_build']=='build/q2-ssm-lds-layout-normal-r627'
assert current['goal_complete']is False
# Preparation reports are immutable checkpoints; later indexes link follow-ups.
for name,filename in [('r637','qwen-attention-native-isa-layout-r637-2026-10-31.json'),
                      ('r638','qwen-attention-wave-staging-preparation-r638-2026-10-31.json')]:
    p=R/'docs/development/validation'/filename;data=read(p)
    md=D/('ATTENTION-CURRENT-ISA-LAYOUT-R637.md'if name=='r637'else'ATTENTION-WAVE-STAGING-PREPARATION-R638.md')
    assert sha(md)==data['document_sha256'],name
result=dict(passed=True,GPU_used=False,raw_operator_samples_verified=96,
            all_signed_timing_cells_verified=8,model_performance_assessed=False,
            receipt_sha256=sha(receipt_path),source_sha256=sha(Path(__file__)))
(H/'publication-check.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result))
