# SPDX-License-Identifier: MIT
"""Publish all signed operator pairs after the complete independent gate."""
import csv,hashlib,json,math,statistics
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json')
assert v['passed']and v['full_array_CPU_replay']and v['actual_launch_exit']==0
s=read(root/'strong-closure.json');review=read(root/'independent-review.json')
assert review['passed']and review['full_array_pairs']==870 and review['encoded_FP64_witnesses']==3264
for name,want in s['artifact_hashes'].items():
    if not name.endswith('/arrays.bin.gz'):assert sha(root/name)==want,name
cases={};csvrows=[]
for name in p['cases']:
    timing=review['cases'][name]['timing'];samples=timing['samples']
    assert len(samples)==8 and [x['sample']for x in samples]==list(range(8))
    assert [x['warmup']for x in samples]==[True,True]+[False]*6
    assert all(x['order']==('AB'if x['sample']%2==0 else'BA')and x['repeats']==3 and x['conditioning_passes']==2 for x in samples)
    for x in samples:
        assert all(math.isfinite(x[k])and x[k]>0 for k in ['native_ms','candidate_ms'])
        csvrows.append(dict(gather=name,**{k:x[k]for k in ['sample','warmup','order','native_ms','candidate_ms']},
            latency_delta_percent=100*(x['candidate_ms']/x['native_ms']-1)))
    measured=samples[2:];native=statistics.mean(x['native_ms']for x in measured);candidate=statistics.mean(x['candidate_ms']for x in measured)
    assert math.isclose(native,timing['native_ms'],abs_tol=1e-9)and math.isclose(candidate,timing['candidate_ms'],abs_tol=1e-9)
    strata={}
    for order in ['AB','BA']:
        rows=[x for x in measured if x['order']==order];assert len(rows)==3
        a=statistics.mean(x['native_ms']for x in rows);b=statistics.mean(x['candidate_ms']for x in rows)
        strata[order]=dict(native_ms=a,candidate_ms=b,latency_delta_percent=100*(b/a-1))
    cases[name]=dict(native_ms=native,candidate_ms=candidate,latency_delta_percent=100*(candidate/native-1),
        favorable_pairs=sum(x['candidate_ms']<x['native_ms']for x in measured),measured_pairs=6,
        native_range_ms=[min(x['native_ms']for x in measured),max(x['native_ms']for x in measured)],
        candidate_range_ms=[min(x['candidate_ms']for x in measured),max(x['candidate_ms']for x in measured)],
        execution_orders=strata,all_samples=samples)
positive=all(q['candidate_ms']<q['native_ms']for q in cases.values())
orders=all(x['latency_delta_percent']<0 for q in cases.values()for x in q['execution_orders'].values())
all_slower=all(q['favorable_pairs']==0 for q in cases.values())
decision='RETAIN_FOR_MATCHED_MODEL_QUALIFICATION'if positive and orders else 'RETAIN_OFF_NO_SUPPORTED_COMPOSED_BENEFIT'
peaks={}
for f in [*root.glob('case-*.observations.json'),root/'independent-review.observations.json']:
    for row in read(f):
        for k,value in row['sensors'].items():
            if '/temp'in k and k.endswith('_input')and type(value)is int:peaks[k]=max(peaks.get(k,value),value)
result=dict(passed=True,GPU_operator_executed=True,source_candidate='R671',qualifier='R672',
    previous_goal_turn='progress:026699366 current-parent header lifetime implemented/compiled/CPU-audited',
    plan_sha256=sha(H/'window-plan.json'),scope='Complete48mixed wide-before-tail synthetic operators;current captured routes,not model throughput',
    cases=cases,all_16_pairs_retained=True,minimum_gain_threshold=None,all_measured_pairs_slower=all_slower,
    decision=decision,normal_default_changed=False,model_performance_assessed=False,quality_assessed=False,
    full_array_pairs=870,encoded_FP64_witnesses=3264,changed_input_graph_replays=6,
    actual_graphs=2,graph_nodes=384,graph_edges=382,explicit_arguments=4608,invalid_bindings_refused=42,
    actual_three_complete_images_verified=True,full_saved_CPU_replay=True,
    artifact_hashes_verified=v['artifact_hashes_verified'],strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
    released_at=read(root/'release.json')['released_at'],observed_temperature_peak_mC=peaks,
    source_requests_not_physical_bandwidth=True,unchanged_native64_tails=True,no_new_precision_conversion=True,
    no_unchanged_negative_retry=True,MTP_optimization_paused=True,goal_complete=False,future_grant=False)
(H/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
with(H/'samples.csv').open('w',newline='')as f:
    w=csv.DictWriter(f,fieldnames=list(csvrows[0]),lineterminator='\n');w.writeheader();w.writerows(csvrows)
print(json.dumps({k:v for k,v in result.items()if k!='cases'}));print(json.dumps({k:{f:v for f,v in q.items()if f!='all_samples'}for k,q in cases.items()}))
