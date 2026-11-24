# SPDX-License-Identifier: MIT
"""Analyze every verified operator sample, retaining both adjacent orders."""
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
plan=read(H/'window-plan.json');want=(H/'window-plan.sha256').read_text().strip()
assert sha(H/'window-plan.json')==want
verified=read(H/'verification.json');replay=read(H/'independent-exact-CPU-replay.json')
assert verified['passed']and verified['external_passed']and replay['passed']
assert replay['saved_review_exactly_reproduced']and replay['actual_CPU_replay']
run=H/plan['label'];strong=read(run/'strong-closure.json');release=read(run/'release.json')
assert sha(run/'strong-closure.json')==verified['strong_sha256']==release['strong_closure_sha256']
assert sha(run/'release.json')==verified['release_sha256']
assert strong['passed']and release['passed']and strong['independent_review_exit_code']==0
for name,wanted in strong['artifact_hashes'].items():assert sha(run/name)==wanted,name
review=read(run/'independent-review.json')
assert review['passed']and review['actual_GPU_launch_proven']and review['full_loaded_storage_exact']
assert review['complete_array_records']==23 and review['complete_elements_checked']==101117952
events=[json.loads(line)for line in(run/'fixture.stdout.jsonl').read_text().splitlines()]
timings=[x for x in events if x['event']=='timing'];numeric=[x for x in events if x['event']=='numeric']
assert len(timings)==96 and len(numeric)==23 and all(x['passed']and x['pair_max_abs']==0 for x in numeric)
specs={x['index']:x for x in plan['numeric_cases']}
rows=[]
for index in sorted({x['index']for x in timings}):
    spec=specs[index];samples=[x for x in timings if x['index']==index]
    assert len(samples)==12 and [x['sample']for x in samples]==list(range(12))
    measured=[x for x in samples if not x['warmup']]
    assert len(measured)==8
    parent=[x['hip_ms']for x in measured if x['arm']==4]
    candidate=[x['hip_ms']for x in measured if x['arm']==1]
    assert len(parent)==len(candidate)==4
    pairs=[]
    for first in(4,6,8,10):
        a,b=samples[first:first+2]
        assert {a['arm'],b['arm']}=={4,1}
        native=a if a['arm']==4 else b
        private=a if a['arm']==1 else b
        pairs.append(dict(order='AB'if a['arm']==4 else'BA',
                          native_sample=native['sample'],candidate_sample=private['sample'],
                          native_ms=native['hip_ms'],candidate_ms=private['hip_ms'],
                          latency_delta_percent=(private['hip_ms']/native['hip_ms']-1)*100))
    orders={}
    for order in('AB','BA'):
        group=[x for x in pairs if x['order']==order]
        orders[order]=(mean(x['candidate_ms']for x in group)/mean(x['native_ms']for x in group)-1)*100
    rows.append(dict(index=index,depth=spec['start']+spec['n'],
        mask='retained-actual-ordinal0'if spec['pattern']==4 else'identical',
        parent_ms=mean(parent),candidate_ms=mean(candidate),
        latency_delta_percent=(mean(candidate)/mean(parent)-1)*100,
        parent_min_ms=min(parent),parent_max_ms=max(parent),
        candidate_min_ms=min(candidate),candidate_max_ms=max(candidate),
        parent_wall_ms=mean(x['wall_ms']for x in measured if x['arm']==4),
        candidate_wall_ms=mean(x['wall_ms']for x in measured if x['arm']==1),
        orders=orders,adjacent_pairs=pairs,candidate_faster_pairs=sum(x['latency_delta_percent']<0 for x in pairs),
        parent_samples=4,candidate_samples=4))
assert len(rows)==8
result=dict(passed=True,actual_GPU_launch_proven=True,exactness_class='exact-to-parent',
    pair_max_abs=0,complete_elements_checked=review['complete_elements_checked'],
    complete_array_records=23,changed_input_graph_replays=3,
    maximum_parent_FP64_abs_error=max(x['parent_FP64_max_abs']for x in numeric),
    maximum_candidate_FP64_abs_error=max(x['candidate_FP64_max_abs']for x in numeric),
    timing_samples=96,warmup_samples=32,measured_samples=64,rows=rows,
    cells_faster_in_both_orders=[dict(depth=x['depth'],mask=x['mask'])for x in rows if all(v<0 for v in x['orders'].values())],
    operator_performance_assessed=True,model_performance_assessed=False,quality_assessed=False,
    minimum_gain_threshold=None,context_cutoff_fitted=False,production_default_changed=False,
    plan_sha256=want,strong_sha256=verified['strong_sha256'],release_sha256=verified['release_sha256'],
    analysis_source_sha256=sha(Path(__file__)))
(H/'timing-summary.json').write_text(json.dumps(result,indent=2)+'\n')
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
with(D/'ATTENTION-WAVE-STAGING-R639-SAMPLES.csv').open('w',newline='')as output:
    writer=csv.DictWriter(output,fieldnames=['index','depth','mask','sample','arm','warmup','hip_ms','wall_ms'],lineterminator='\n')
    writer.writeheader()
    for sample in timings:
        spec=specs[sample['index']]
        writer.writerow({**{k:sample[k]for k in('index','sample','arm','warmup','hip_ms','wall_ms')},
            'depth':spec['start']+spec['n'],'mask':'retained-actual-ordinal0'if spec['pattern']==4 else'identical'})
print(json.dumps(dict(passed=True,actual_GPU_launch_proven=True,
    rows=[{k:x[k]for k in('depth','mask','parent_ms','candidate_ms','latency_delta_percent','orders')}for x in rows],
    model_performance_assessed=False)))
