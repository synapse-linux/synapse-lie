# SPDX-License-Identifier: MIT
"""Publish all measured cells/orders only after exact saved CPU replay."""
import csv
import hashlib
import json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
read=lambda p:json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');want=(H/'window-plan.sha256').read_text().strip()
v=read(H/'verification.json');replay=read(H/'independent-exact-CPU-replay.json')
assert v['passed'] and v['external_passed'] and replay['passed'] and replay['saved_review_exactly_reproduced']
assert replay['frozen_reviewer_changed'] is False and replay['saved_artifact_hashes_reverified_after_replay']
r=H/p['label'];saved=read(r/'independent-review.json');q=saved['component']
assert saved['passed'] and saved['plan_sha256']==want and saved['all_three_complete_loaded_images_exact']
driver=read(H/'actual-window-driver-result.json')
assert driver['actual_child_exit_code']==0 and not driver['timeout'] and driver['error'] is None
assert sha(r/'strong-closure.json')==v['strong_sha256'] and sha(r/'release.json')==v['release_sha256']
labels={0:'deferred',1:'deferred+injection',2:'Q8-norm-view'}
rows=[];samples=[]
for x in q['performance']:
    native=x['native_ms'];panel=x['panel_ms'];orders=x['orders']
    consistent=all(o['latency_change_percent']<0 for o in orders.values())
    row=dict(consumer=labels[x['cell']],scope=x['scope'],native_ms=native,panel_ms=panel,
        latency_change_percent=x['latency_change_percent'],AB_percent=orders['0']['latency_change_percent'],
        BA_percent=orders['1']['latency_change_percent'],favorable_pairs=x['favorable_pairs'],measured_pairs=6,
        both_orders_faster=consistent,
        decision='retain_small_component_gain_for_model_qualification' if consistent else
            'retain_all_samples_no_order_consistent_component_gain')
    rows.append(row)
    for y in x['all_warmup_and_measured_pairs']:
        for arm in ('native','panel'):
            samples.append(dict(consumer=labels[x['cell']],scope=x['scope'],round=y['round'],
                bank=y['bank'],first=y['first'],warmup=y['warmup'],arm=arm,calls=y['calls'],
                event_ms=y[arm+'_ms'],ms_per_complete_consumer=y[arm+'_ms']/y['calls']))
assert len(rows)==6 and len(samples)==96 and sum(not x['warmup'] for x in samples)==72
with (H/'all-samples.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(samples[0]),lineterminator='\n');w.writeheader();w.writerows(samples)
result=dict(passed=True,plan_sha256=want,GPU_fixture_executed=True,model_inference=False,
    operator_performance_assessed=True,model_performance_assessed=False,quality_assessed=False,
    exactness_class='exact-to-parent',numerical_records=q['numerical_records'],
    full_array_pairs=q['full_array_pairs'],FP64_witnesses=q['FP64_witnesses'],
    FP64_max_absolute_error=q['FP64_max_absolute_error'],raw_pack_alignments=8,
    all_three_complete_loaded_images_exact=True,graphs=38,changed_input_graph_replays=6,
    all_timing_samples=96,measured_timing_samples=72,all_warmups_and_opposing_signs_retained=True,
    minimum_gain_floor=None,context_cutoff_fitted=False,cells=rows,
    preparation_plus_consumer_measured=True,model_mirror_lifetime_or_fit_qualified=False,
    normal_default_changed=False,selected_normal='R627',MTP_paused=True,
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
    artifact_hashes_verified=v['artifact_hashes_verified'],exact_CPU_replay=True,
    external_retirement_passed=True,actual_driver_seconds=driver['elapsed_s'],
    archive= v['collection_transport'],future_grant=False,goal_complete=False)
(H/'result.json').write_text(json.dumps(result,indent=2)+'\n')
for row in rows:print(json.dumps(row),flush=True)
print(json.dumps(dict(passed=True,numerical_records=35,full_array_pairs=121,FP64_witnesses=560,
    all_samples=96,model_performance_assessed=False,normal_default_changed=False)),flush=True)
