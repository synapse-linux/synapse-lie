# SPDX-License-Identifier: MIT
"""Post-freeze exact-decimal sample publication, never model-rate extrapolation."""
import csv,hashlib,json,math
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json')
assert v['passed']and v['full_array_CPU_replay']and v['external_passed']and v['artifact_hashes_verified']==29
assert read(H/'remote-full-array-replay.json')['artifact_hashes_reverified_after_replay']
driver=read(H/'actual-window-driver-result.json');assert driver['actual_child_exit_code']==0 and not driver['timeout']and driver['error']is None
review=read(root/'independent-review.json');assert review['passed']and review['operator_performance_assessed']
case=review['case_results']['numerical']
logs=[json.loads(x,parse_float=Decimal)for x in(root/'numerical/fixture.stdout.jsonl').read_text().splitlines()]
raw=[x for x in logs if 'timing_round'in x];assert len(raw)==28
samples=[];means={}
for m in [16384,13312]:
    rows=[x for x in raw if x['m']==m];assert [x['timing_round']for x in rows]==list(range(14))
    assert all(x['calls']==96 and x['first']==x['timing_round']%2 and x['warmup']==(x['timing_round']<2)and x['conditioning_replays']==8 for x in rows)
    selected=rows[2:]
    def totals(rows):
        a=sum(Fraction(x['native_ms'])for x in rows);b=sum(Fraction(x['candidate_ms'])for x in rows)
        return dict(native_ms_per_call=float(a/(96*len(rows))),candidate_ms_per_call=float(b/(96*len(rows))),
            latency_delta_percent=float((b/a-1)*100),native_ms_per_call_exact=str(a/(96*len(rows))),
            candidate_ms_per_call_exact=str(b/(96*len(rows))),faster_pairs=sum(x['candidate_ms']<x['native_ms']for x in rows),pairs=len(rows))
    summary=totals(selected);summary['orders']={str(order):totals([x for x in selected if x['first']==order])for order in [0,1]}
    frozen=case['timing'][str(m)]
    for key in ['native_ms_per_call','candidate_ms_per_call','latency_delta_percent']:
        assert math.isclose(summary[key],frozen[key],rel_tol=1e-11,abs_tol=1e-11),(m,key)
    assert summary['faster_pairs']==frozen['improving_pairs']
    for order,data in summary['orders'].items():
        saved=next(x for x in frozen['order_strata']if x['first_arm']==int(order))
        assert math.isclose(data['latency_delta_percent'],saved['latency_delta_percent'],rel_tol=1e-11,abs_tol=1e-11)
    means[str(m)]=summary
    for x in rows:
        a,b=Fraction(x['native_ms']),Fraction(x['candidate_ms'])
        samples.append(dict(M=m,K=2560,round=x['timing_round'],status='warmup'if x['warmup']else'measured',
            first='candidate'if x['first']else'native',calls=96,conditioning_graph_replays=8,
            native_event_ms=str(x['native_ms']),candidate_event_ms=str(x['candidate_ms']),
            native_ms_per_call=f'{float(a/96):.12f}',candidate_ms_per_call=f'{float(b/96):.12f}',
            latency_delta_percent=f'{float((b/a-1)*100):.9f}'))
assert all(x['latency_delta_percent']>0 for x in means.values())
observations=[x for f in root.glob('*.observations.json')for x in read(f)]
cpu=max(x['sensors']['k10temp/temp1_input']for x in observations if 'k10temp/temp1_input'in x['sensors'])/1000
gpu=max(x['sensors']['amdgpu/temp1_input']for x in observations if 'amdgpu/temp1_input'in x['sensors'])/1000
release=read(root/'release.json');admission=read(root/'admission.json')
assert sha(root/'release.json')==v['release_sha256']and sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
result=dict(passed=True,decision='NO_SUPPORTED_OPERATOR_BENEFIT_RETAIN_OFF',operator_numerics_passed=True,
    timing=means,all28pairs_preserved=True,warmup_pairs=4,measured_pairs=24,
    full_output_pairs=103,FP64_witnesses=76,timed_complete_arrays=168,changed_input_graph_replays=3,
    invalid_bindings_refused=21,graphs=5,nodes=14,edges=9,explicit_pointer_arguments=42,
    frozen_fixture_review_driver_exit=0,artifact_hashes_verified=29,local_artifacts=28,
    complete_remote_archive_bytes=read(H/'remote-full-array-replay.json')['raw_arrays_bytes']['numerical'],
    full_remote_CPU_replay=True,external_retirement_passed=True,CPU_peak_C=cpu,GPU_peak_C=gpu,
    plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
    admitted_at=admission['at'],released_at=release['released_at'],supervisor_pid=admission['supervisor_pid'],
    supervisor_start_ticks=admission['supervisor_start_ticks'],model_inference=False,model_performance_assessed=False,
    quality_assessed=False,normal_default_changed=False,MTP_paused=True,postprocessing_added_after_freeze=True,future_grant=False)
(H/'publication.json').write_text(json.dumps(result,indent=2)+'\n')
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
with(D/'Q8-PAIRED-TRANSPORT-COMPONENT-R668-SAMPLES.csv').open('w',newline='')as f:
    writer=csv.DictWriter(f,fieldnames=list(samples[0]),lineterminator='\n');writer.writeheader();writer.writerows(samples)
lines=['<!-- SPDX-License-Identifier: MIT -->','# R668: complete current-Q8 paired LDS GPU test','',
    'The complete numerical/graph/image gate passes. Neither reached shape has',
    'a supported latency benefit;the private variant remains OFF. No unchanged',
    'model retry or normal selection follows. This tests operator milliseconds,',
    'not original-model PP/TG or task quality.','',
    '| M, K2560 | Current native ms/call | Paired LDS ms/call | Latency change | Faster pairs |',
    '|---:|---:|---:|---:|---:|']
for m,x in means.items():lines.append(f"| {m} | {x['native_ms_per_call']:.9f} | {x['candidate_ms_per_call']:.9f} | {x['latency_delta_percent']:+.6f}% | {x['faster_pairs']}/12 |")
lines+=['','| M | Native-first latency change | Candidate-first latency change |',
    '|---:|---:|---:|']
for m,x in means.items():lines.append(f"| {m} | {x['orders']['0']['latency_delta_percent']:+.6f}% | {x['orders']['1']['latency_delta_percent']:+.6f}% |")
lines+=['',
    'All28pairs,including four declared warmups and every slower/faster pair,',
    'are preserved. M13312 native-first has a small favorable sign while the',
    'reverse order is unfavorable;it is not a qualified shape-specific gain.',
    'There is no minimum gain threshold or timing-fitted context cutoff.',
    'Three distinct original-Q8 banks,8equal conditioning graph replays per',
    'arm,32three-bank timed graph replays/96complete calls per arm. Copies,',
    'archive,oracles and graph construction are outside the GPU event interval.',
    'No particular occupancy/cache/bandwidth cause or statistical significance',
    'is inferred from these small observed costs.','',
    '## Actual execution and correctness','',
    'The exact audited R667 numerical object is linked without recompilation.',
    'All96current native functions/full metadata are preserved;the complete',
    '97-function module is byte-verified inside the executable and in both',
    'actually loaded storage roles. The actual graphs bind5graphs/14nodes,',
    'nine edges and42original pointer values. Both entries use64threads and',
    'one output row/CTA. Original Q8_0/Q8_1 values,DP4A,rounded F32 products,',
    'ten ordered FMA updates,butterfly,one barrier and2560LDSbytes remain.',
    'Only product/scale LDS layout differs. No new precision narrowing occurs.','',
    'All103complete output pairs,19encoded operand cases,76independent FP64',
    'witnesses,168timed full-array checks,guards/tails,21invalid bindings and',
    'three changed-input graph replays pass. Wrong-output controls still fail.',
    'These are synthetic original-format operator checks,not a model-quality',
    'qualification. The smaller154-packet/35VGPR static body does not prove a',
    'speedup over175packets/36VGPR;the actual complete operator is decisive.','',
    '## Collection and retirement','',
    'Masked preflight,fixture,frozen reviewer,original driver and independent',
    'full saved CPU replay all exit0.29artifact hashes verify:28small files',
    'are local,the complete719,534,664-byte gzip stays remote and is rehashed',
    'before/after full CPU replay. Replay reproduces the unchanged frozen review.',
    'Two external scans find ownedPID/start/groups absent,KFDempty,unchanged',
    'boot/modelstat and exact registry/strong/release links. Scans precedeCPU',
    'replay;no extra later scan or waived-lock/port operation is claimed.',
    f'Observed CPU/GPU peaks{cpu:.3f}/{gpu:.3f}C,CPUbound100C. Owner waiver:',
    'leases=[]/ports=[];no owned GPUjob,lease,waiter,reservation or futuregrant.',
    'No model inference,remote build/install/tuning/conversion/cleanup occurs.','',
    'Three qualifier reader CTests,60method/20fresh-state controls and the real',
    'exit7 child test pass. Wrong numerical-object digest is refused before',
    'linking. The original numerical/graph/timing fixture and FP64/archive',
    'helpers remain byte-identical;only opt-in metadata/dispatch is added.','',
    'Do not rerun this unchanged instance or add a model caller. Preserve all',
    'prior layout/scale/row/address counterevidence without vetoing the Q8',
    'family. Continue source-priced current Q8/HC fixed-path delivery analysis',
    'for a distinct byte/work reduction. Normal R654 remains selected;MTP',
    'optimization stays paused;the2300PP/37ordinaryAR objective remains open.','',
    'Plan `'+result['plan_sha256']+'`.',
    'Strong `'+result['strong_sha256']+'`.',
    'Release `'+result['release_sha256']+'` at `'+release['released_at']+'`.','',
    '[Every warmup and measured sample](Q8-PAIRED-TRANSPORT-COMPONENT-R668-SAMPLES.csv).',
    '[Source,actual CPU tests and ISA](Q8-PAIRED-TRANSPORT-PREPARATION-R667.md).',
    '[Current complete phase attribution](CURRENT-PHASE-COSTS-R663.md).']
(D/'Q8-PAIRED-TRANSPORT-COMPONENT-R668.md').write_text('\n'.join(lines)+'\n')
(R/'docs/development/validation/qwen-q8-paired-transport-component-2026-10-31.json').write_text(json.dumps(result,indent=2)+'\n')
c=read(E/'CURRENT.json')
receipt=dict(label=p['label'],plan_sha256=result['plan_sha256'],strong_sha256=result['strong_sha256'],release_sha256=result['release_sha256'],
    released_at=release['released_at'],passed=True,actual_exit_code=0,artifact_hashes_verified=29,
    external_retirement_passed=True,exact_CPU_replay=True,leases=[],ports=[],future_grant=False)
c['latest_release']=receipt;c['latest_actual_release']=receipt;c['latest_remote_window']=receipt
c['active_gpu_window']=None;c['runtime']=None;c['active_runtime']=None;c['owned_gpu_work_remaining']=False;c['pending_frozen_scope']=None
c['latest_completed_block']='R668 actual complete Q8 paired-LDS operator:103pairs/76FP64/3graphs/29hashes/fullCPUreplay/two scans pass;M16384latency+0.058492%,M13312+0.119725%,no supported benefit,privateOFF.'
c['next']='Inspect source-priced current Q8/HC fixed-path producer/consumer delivery and existing variants for a distinct byte/work-reduction mechanism. Do not retry unchanged R668 or promote its small favorable order stratum;normalR654retained,MTPpaused,no newGPUscope.'
c['previous_goal_turn_classification']='progress:8fefef55b implemented/compiled/tested R666-R667 pairedQ8 candidate with96native functions exact'
c['current_goal_turn_classification']='progress:R668actual GPU full numerics/graphs/images/paired operator results,29hashes/exactCPUreplay/strongrelease/external retirement'
c['last_goal_turn_classification']=c['current_goal_turn_classification'];c['last_goal_turn']=dict(classification='progress',closed=c['latest_completed_block'],goal_complete=False)
c['selected']='R654automatic shared HC/SSM delivery qualified byR655;R648retained.PrivateR662Q2,R665SSMloop,R668Q8pairedtransport allOFF;no model/default change from these negatives.'
c['r668']=dict(result,stage='complete_negative',report=str((D/'Q8-PAIRED-TRANSPORT-COMPONENT-R668.md').relative_to(R)))
c['r667']['actual_GPU_followup']='R668 complete numerical/graph/image/timing gate passed;no supported latency gain;private remainsOFF'
(E/'CURRENT.json').write_text(json.dumps(c,indent=2)+'\n')
print(json.dumps(dict(passed=True,decision=result['decision'],timing=means,hashes=29,CPU_peak_C=cpu,GPU_peak_C=gpu)))
