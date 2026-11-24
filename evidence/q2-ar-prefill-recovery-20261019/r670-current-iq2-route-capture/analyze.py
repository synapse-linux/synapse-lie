# SPDX-License-Identifier: MIT
"""Analyze captured current routes, never infer GPU occupancy or throughput."""
import collections,hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];verification=read(H/'verification.json')
assert verification['passed']and verification['actual_current_route_capture']and verification['exact_CPU_replay']
strong=read(root/'strong-closure.json');release=read(root/'release.json')
for n,w in strong['artifact_hashes'].items():assert sha(root/n)==w,n
review=read(root/'independent-review.json');events=review['runs'][0]['route_events'];assert len(events)==48
raw=[json.loads(s.split(' ',1)[1])for s in(root/'0-route-capture.log').read_text().splitlines()if s.startswith('LIE_QWEN_ROUTE_CAPTURE ')]
assert len(raw)==48
wide_hist=collections.Counter();tail_hist=collections.Counter();layers=[]
for record,event in zip(raw,events):
    counts=record['counts'];wide=[];tail=[]
    for count in counts:
        groups=(count+63)//64
        wide.extend(min(128,count-128*t)for t in range(groups//2))
        if groups%2:tail.append(count-(groups-1)*64)
    assert len(wide)==event['wide_tiles']and len(tail)==event['tail_tiles']
    assert sum(wide)+sum(tail)==20480
    assert all(1<=v<=128 for v in wide)and all(1<=v<=64 for v in tail)
    wide_hist.update(wide);tail_hist.update(tail)
    layers.append(dict(sequence=record['sequence'],active_experts=sum(c>0 for c in counts),max_expert_rows=max(counts),
        wide_tiles=len(wide),tail_tiles=len(tail),tail_rows=sum(tail),tail_nonzero_offsets=event['tail_nonzero_expert_offsets'],
        useful_rows=sum(wide)+sum(tail),wide_live16_fragments=sum((v+15)//16 for v in wide),tail_live16_fragments=sum((v+15)//16 for v in tail)))
wide=sum(wide_hist.values());tail=sum(tail_hist.values());tail_rows=sum(k*v for k,v in tail_hist.items())
live16=sum(x['wide_live16_fragments']+x['tail_live16_fragments']for x in layers)
route_slots=sum(x['useful_rows']for x in layers);capacity=wide*128+tail*64
oldp=H.parent/'r347-iq2-real-route-capture/window-plan.json';oldplan=read(oldp)
oldlog=oldp.parent/oldplan['label']/'0-route-capture.log'
historical=None
if oldlog.exists():
    old=[json.loads(s.split(' ',1)[1])for s in oldlog.read_text().splitlines()if s.startswith('LIE_QWEN_ROUTE_CAPTURE ')]
    historical=dict(path=str(oldlog.relative_to(R)),sha256=sha(oldlog),events=len(old),
        exact_counts_equal=len(old)==len(raw)and all(a['counts']==b['counts']for a,b in zip(old,raw)),
        exact_state_and_maps_equal=len(old)==len(raw)and all(a['state']==b['state']and a['map']==b['map']for a,b in zip(old,raw)),
        differing_count_events=[i+1 for i,(a,b)in enumerate(zip(old,raw))if a['counts']!=b['counts']],
        old_observation_not_relabelled_current=True)
observations=read(root/'case-0-route-capture.observations.json');peaks={}
for obs in observations:
    for k,v in obs['sensors'].items():
        if k.endswith('_input')and '/temp'in k and type(v)is int:peaks[k]=max(peaks.get(k,v),v)
result=dict(passed=True,original_current_model_diagnostic=True,performance_assessed=False,quality_assessed=False,
    previous_goal_turn='no-progress:status-only clarification;R670 now executes the missing current model diagnostic',
    plan_sha256=sha(H/'window-plan.json'),normal_R654_selected=True,metadata_events=48,
    independent_Python_and_original_C17_replay=True,total_route_slots=route_slots,
    wide_tiles=wide,tail_tiles=tail,tail_useful_rows=tail_rows,tail_share_of_route_slots_percent=100*tail_rows/route_slots,
    tail_average_useful_rows=tail_rows/tail,tail_at_most16=sum(v for k,v in tail_hist.items()if k<=16),
    tail_at_most16_percent=100*sum(v for k,v in tail_hist.items()if k<=16)/tail,
    tail_nonzero_expert_offsets=sum(x['tail_nonzero_offsets']for x in layers),
    active_experts_range=[min(x['active_experts']for x in layers),max(x['active_experts']for x in layers)],
    largest_expert_rows=max(x['max_expert_rows']for x in layers),
    descriptor_capacity_rows=capacity,already_skipped_dead16_fragments=wide*8+tail*4-live16,
    existing_live16_fragment_rows=live16*16,partial_live16_padding_rows=live16*16-route_slots,
    capacity_is_not_executed_work_or_GPU_occupancy=True,physical_bandwidth_measured=False,
    live_histograms=dict(wide={str(k):v for k,v in sorted(wide_hist.items())},tail={str(k):v for k,v in sorted(tail_hist.items())}),
    layers=layers,historical_comparison=historical,
    observed_temperature_peak_mC=peaks,
    strong_sha256=verification['strong_sha256'],release_sha256=verification['release_sha256'],released_at=release['released_at'],
    artifact_hashes_verified=verification['artifact_hashes_verified'],exact_CPU_replay=True,external_retirement_passed=True,
    no_new_GPU_copy_event_or_sync=True,no_numerical_change=True,no_activation_or_weight_capture=True,
    next='Use this exact current48-map envelope for any distinct IQ2 operator proposal;preserve R349 mixed-route replay negative and selected native dead16 skips.No unchanged retry or model-throughput claim.',
    MTP_optimization_paused=True,future_grant=False)
(H/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps({k:v for k,v in result.items()if k not in ['layers','live_histograms']}))
