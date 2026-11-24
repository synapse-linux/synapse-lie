# SPDX-License-Identifier: MIT
"""Publish complete HC GPU qualification and every timing pair, including loss."""
import csv
import hashlib
import json
from pathlib import Path
import shutil

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json')
review=read(root/'independent-review.json');strong=read(root/'strong-closure.json');release=read(root/'release.json')
replay=read(H/'remote-full-array-replay.json');external=read(H/'external-check.json')
driver=read(H/'actual-window-driver-result.json')
assert all(x['passed'] for x in (v,review,strong,release,replay,external))
assert driver['actual_child_exit_code']==0 and not driver['timeout'] and driver['error'] is None
assert strong['commands']==[dict(case='operand-buffer',index=0,actual_exit_code=0)]
assert strong['independent_review_exit_code']==0
assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
assert sha(root/'release.json')==v['release_sha256']==external['release_sha256']
assert v['artifact_hashes_verified']==len(strong['artifact_hashes'])==33 and v['full_array_CPU_replay']
assert replay['identical_to_frozen_review'] and replay['artifact_hashes_verified']==strong['artifact_hashes']
assert len(external['scans'])==2 and all(not x['kfd'] and not x['owned_pids'] and not any(x['groups'].values()) for x in external['scans'])
for group in ('source_sha256','analysis_source_sha256'):
    for name,want in p[group].items():assert sha(R/name)==want,name
q=review['component'];t=q['timing'];rows=t['pairs'];measured=[x for x in rows if not x['warmup']]
assert len(rows)==14 and len(measured)==12 and t['improving_pairs']==0
assert q['full_array_pairs']==120 and q['fp64_witnesses']==216 and q['negative_controls']==36
assert q['timed_complete_arrays']==168 and q['graph']['explicit_arguments']==32 and q['graph']['kernel_nodes']==8
strata={}
for order in (0,1):
    selected=[x for x in measured if x['first']==order];assert len(selected)==6
    parent=sum(x['parent_ms'] for x in selected)/(6*48)
    candidate=sum(x['fused_ms'] for x in selected)/(6*48)
    strata[str(order)]=dict(pairs=6,parent_ms_per_call=parent,candidate_ms_per_call=candidate,
        latency_delta_percent=100*(candidate/parent-1))
assert all(x['latency_delta_percent']>0 for x in strata.values())
with (D/'HC-DOWN-BUFFER-COMPONENT-R626-SAMPLES.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=['round','warmup','first','calls_per_event','parent_event_ms',
        'candidate_event_ms','parent_ms_per_call','candidate_ms_per_call','latency_delta_percent'],lineterminator='\n')
    writer.writeheader()
    for x in rows:
        writer.writerow(dict(round=x['timing_round'],warmup=x['warmup'],first=x['first'],calls_per_event=x['calls'],
            parent_event_ms=x['parent_ms'],candidate_event_ms=x['fused_ms'],
            parent_ms_per_call=x['parent_ms']/x['calls'],candidate_ms_per_call=x['fused_ms']/x['calls'],
            latency_delta_percent=100*(x['fused_ms']/x['parent_ms']-1)))
peak={}
for file in root.glob('*.observations.json'):
    for row in read(file):
        for name,value in row['sensors'].items():
            if name.startswith(('k10temp/temp','amdgpu/temp')) and name.endswith('_input'):
                device=name.split('/')[0];peak[device]=max(peak.get(device,-999999),value)
assert peak['k10temp']<=100000
decision=dict(candidate_private_OFF=True,normal_default_promoted=False,unchanged_GPU_retry_planned=False,
    reason='Complete operator is slower in all12measured pairs and both order strata despite exact arrays/FP64/graphs/modules;fewer static packets/usedVGPR do not establish a runtime benefit.',
    no_arbitrary_gain_floor=True,model_benchmark_not_justified_for_this_unchanged_variant=True,
    no_AR_performance_inference=True,hardware_cause_identified=False,
    next='Deliver the accepted R623 ordinary-prefill LDS layout through the normal shared C17/kernel-plan/source/build path,retaining current control/numerics and unsupported-shape fallback;MTP paused. Reprice the next measured hotspot after delivery.')
result=dict(schema='lie.qwen.hc-down-buffer-component.v1',passed=True,
    actual_GPU_test=True,actual_model_test=False,performance_scope='Complete isolated original-F16 HC-down/SiLU/F32/RN-half operator',
    plan_sha256=sha(H/'window-plan.json'),label=p['label'],
    parent_ms_per_call=t['parent_ms_per_call'],candidate_ms_per_call=t['fused_ms_per_call'],
    latency_delta_percent=t['latency_delta_percent'],improving_pairs=0,measured_pairs=12,
    warmup_pairs=2,order_strata=strata,complete_array_pairs=120,private_candidate_array_pairs=104,
    native_fallback_array_pairs=16,FP64_witnesses=216,deliberate_one_bit_array_faults_rejected=36,
    timed_complete_arrays=168,changed_input_graph_replays=3,graph=q['graph'],
    actual_loaded_comparison_module_verified=True,fallback_module_runtime_capture_claimed=False,
    artifact_hashes_verified=33,local_hashes_verified=32,raw_archive_retained_remotely=True,
    raw_archive=review['raw_archive'],exact_saved_full_array_CPU_replay=True,
    external_two_scans_pass=True,extra_post_replay_scan_claimed=False,
    original_F16_values_and_ordered_math_preserved=True,new_quantization=False,new_precision_narrowing=False,
    CPU_peak_C=peak['k10temp']/1000,GPU_peak_C=peak['amdgpu']/1000,CPU_limit_C=100,
    actual_driver=driver,actual_commands=strong['commands'],independent_review_exit_code=0,
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],
    decision=decision,normal_default_changed=False,selected='R584',MTP_paused=True,quality_assessed=False,
    leases=[],lease_policy='owner-waived-five-fds',ports=[],waived_checks_claimed=False,
    future_grant=False,owned_GPU_work_remaining=False,goal_complete=False)
(H/'result.json').write_text(json.dumps(result,indent=2)+'\n')
receipt=R/'docs/development/validation/qwen-hc-down-buffer-component-r626-2026-10-30.json'
receipt.write_text(json.dumps(result,indent=2)+'\n')
old=D/'HC-DOWN-BUFFER-QUALIFIER-R626.md';preserved=D/'HC-DOWN-BUFFER-QUALIFIER-R626-PREPARATION.md'
assert not preserved.exists();shutil.copyfile(old,preserved)
lines=['<!-- SPDX-License-Identifier: MIT -->','# R626: actual HC-down raw-buffer GPU result','',
    '**Full numerical qualification passes; the candidate is slower and stays private OFF.**',
    'R625 static instruction reductions do not become a speed claim. R623\'s separately qualified SSM prefill improvement is unaffected and remains accepted for normal shared-core delivery.','',
    '| Complete operator | Mean ms/call | Latency change | Faster pairs |','|---|---:|---:|---:|',
    f"| Native current fixed surface | {t['parent_ms_per_call']:.9f} | Reference | — |",
    f"| Original F16 raw-buffer128 candidate | {t['fused_ms_per_call']:.9f} | {t['latency_delta_percent']:+.6f}% | 0/12 |",'',
    'No original-model inference, PP/TG throughput or decode speed is measured. This variant changes only operand addressing at M320/K10240/T2048,64x32/BK256/NBUF1,eight wave32/256threads. Same F16 bits,ordered K16 FP32 chains,scale0.25,SiLU,F32 then RN-half,both stores and all barriers. No new quantization or precision narrowing.','',
    '## Actual qualification and closure','',
    'One actual GPU fixture and frozen independent review exit0.120 complete array pairs pass(104selected-shape/16separately labelled native fallback),216FP64 witnesses,guards/immutable operands,36deliberate one-bit defects rejected,168timed complete arrays and three changed-input graph replays. Eight actual graph nodes bind32explicit pointer arguments and five edges. Parent and candidate are distinct symbols in the same exact captured loaded module; no runtime capture of the generic fallback module is claimed.','',
    'All33artifact hashes verify(32local plus the remotely retained complete raw archive). An independently executed GPU-masked CPU replay consumes every saved array and exactly reproduces the frozen review. Two external scans verify owned PID/start/groups absent,KFDempty,model-stat/boot/registry/strong/release links. These scans precede the CPU replay; no extra scan is claimed. Leases=[]/ports=[] are owner-waived,not checks performed.','',
    '## Every timing pair','',
    'Three distinct W/Xbanks,48complete calls per event,500ms equal idle and64three-bank graph replays(192calls) per arm outside events. Two declared warmup pairs remain visible and are excluded from the12measured-pair means. No slow sample is discarded.','',
    '| Round | Warmup | First | Native ms/call | Candidate ms/call | Latency change |','|---:|---|---|---:|---:|---:|']
for x in rows:
    lines.append(f"| {x['timing_round']} | {'yes' if x['warmup'] else 'no'} | {'native' if x['first']==0 else 'candidate'} | {x['parent_ms']/48:.9f} | {x['fused_ms']/48:.9f} | {100*(x['fused_ms']/x['parent_ms']-1):+.6f}% |")
lines+=['','[Every raw event and normalized sample](HC-DOWN-BUFFER-COMPONENT-R626-SAMPLES.csv).','']
for key,x in strata.items():
    lines.append(f"{'Native-first' if key=='0' else 'Candidate-first'}: {x['parent_ms_per_call']:.9f}to{x['candidate_ms_per_call']:.9f}ms/call({x['latency_delta_percent']:+.6f}%).")
lines+=['','## Decision and scope limits','',
    'The raw-buffer candidate loses in every measured pair and both orders,so no unchanged model benchmark or default promotion follows. Static packets598to577 and usedVGPR138to126 did not improve runtime;reservedVGPR remains248,SGPR rises17to25,LDS50688/scratch0 stay unchanged. This result does not identify cache,instruction-latency or occupancy cause and does not veto raw buffers in other operators or shapes.','',
    f"CPU/GPU peaks{result['CPU_peak_C']:.3f}/{result['GPU_peak_C']:.3f}C;CPU limit100C. Strong `{v['strong_sha256']}`;release `{v['release_sha256']}` at`{release['released_at']}`. No own GPUjob or futuregrant remains.",'',
    decision['next'],'',
    '[Actual result receipt](../../../../../development/validation/qwen-hc-down-buffer-component-r626-2026-10-30.json).',
    '[CPU/preparation checkpoint and unchanged numerical object](HC-DOWN-BUFFER-QUALIFIER-R626-PREPARATION.md).','',
    '- [Collected hashes, actual exits and external verification](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r626-hc-down-buffer-component/verification.json).',
    '- [Exact full saved-array CPU replay](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r626-hc-down-buffer-component/remote-full-array-replay.json).',
    '- [Frozen actual reviewer result](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r626-hc-down-buffer-component/'+p['label']+'/independent-review.json).','']
old.write_text('\n'.join(lines))
index=D/'LATEST-EXPERIMENT-TESTS.md';text=index.read_text()
row=next(x for x in text.splitlines() if x.startswith('| R626 complete HC-buffer qualifier |'))
text=text.replace(row,'| R626 actual HC-buffer GPU comparison | Full120array pairs/216FP64/3changed graphs/loaded module/33hashes/exact CPUreplay/two scans pass | Complete operator0.727548to0.760330ms,+4.505816%latency,0/12faster pairs | Numerical pass,timing negative;privateOFF,no unchanged model retry |',1)
text=text.replace('R625 and R626 have actual CPU/static/reader tests but no HC-buffer GPU result\nyet.',
    'R625 now has the actual R626 HC-buffer GPU result: full numerical pass but\n+4.505816% slower in all12pairs,so that variant stays private OFF.')
index.write_text(text)
readme=R/'README.md';text=readme.read_text()
intro='''The [actual R626 HC-down buffer comparison](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-BUFFER-QUALIFIER-R626.md)
passes full GPU numerical/graph/loaded-module qualification and exact saved CPU
replay, but complete operator latency increases **0.727548 to0.760330ms
(+4.505816%)**, with0/12faster pairs. All33hashes and two external scans pass.
The candidate stays private OFF; no model/decode gain or precision change.
R623's separate positive prefill layout remains accepted for normal delivery.

'''
text=text.replace('# Synapse LIE\n\n','# Synapse LIE\n\n'+intro,1)
text=text.replace('R626 may now request fresh\nadmission for its prepared complete HC operator test; no GPU work remains.',
    'R626 has since completed its independent\n+HC operator test above; no GPU work remains.')
text=text.replace('No R626 GPU run,\nloaded-module capture or speed result is claimed; its R623 predecessor is now closed.',
    'Its actual R626 GPU result\n+is published above; this paragraph records the earlier preparation checkpoint.')
readme.write_text(text)
progress=R/'docs/PROGRESS.md'
entry=f'''## 2026-10-30 — R626 actual HC-buffer GPU numerical pass, timing negative

One GPUfixture/frozen review exit0;120full-array pairs(104selected/16native
fallback),216FP64,36deliberate array faults,168timed arrays,three changed-input
graph replays and actual distinct four-pointer symbols/loaded comparison module
all pass.33hashes,exact full saved-array GPU-masked CPU replay and two external
retirement scans pass;all actual failures/exit codes remain preserved.

Complete operator{t['parent_ms_per_call']:.9f}to{t['fused_ms_per_call']:.9f}ms,
{t['latency_delta_percent']:+.6f}%latency,0/12pairs improve;both order strata lose.
Fewer static instructions/usedVGPR therefore establish no runtime benefit.
OriginalF16values,ordered math,geometry,all barriers and both outputs remain
unchanged. No model PP/TG or AR measurement;no quantization/precision change.
Candidate privateOFF,no unchanged model retry. R623prefill positive is retained
and normal shared-core delivery is the next priority. R584selected,MTPpaused.
CPU/GPU peaks{result['CPU_peak_C']:.3f}/{result['GPU_peak_C']:.3f}C,limitCPU100C.
No own GPUjob/FD/lease/futuregrant;waived FD/port checks are not claimed.

[Full numerical proof, all14timing pairs and negative decision](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-BUFFER-QUALIFIER-R626.md).

'''
progress.write_text(entry+progress.read_text())
state=read(E/'CURRENT.json')
latest=dict(label=p['label'],plan_sha256=result['plan_sha256'],strong_sha256=v['strong_sha256'],
    release_sha256=v['release_sha256'],released_at=release['released_at'],passed=True,external_passed=True,
    exact_CPU_replay=True,artifact_hashes_verified=33,future_grant=False)
for key in ('latest_release','latest_actual_release','latest_remote_window','latest_window'):state[key]=latest
state['active_gpu_window']=state['active_runtime']=None;state['owned_gpu_work_remaining']=False
state['goal_complete']=state['goal_achieved']=False
state['r626']=dict(status='ACTUAL_GPU_COMPLETE_NUMERICAL_PASS_TIMING_NEGATIVE',
    receipt=str(receipt.relative_to(R)),latency_delta_percent=t['latency_delta_percent'],
    improving_pairs=0,measured_pairs=12,decision=decision)
state['r625']['actual_GPU_followup']='r626'
state['latest_completed_block']='R626 complete HC-buffer GPU qualifier passes numerics/replay/closure but loses all12timing pairs;privateOFF. R623prefill positive retained for normal delivery.'
for key in ('next','next_action','next_available_safe_action','current_work','next_CPU_action'):state[key]=decision['next']
(E/'CURRENT.json').write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(dict(passed=True,actual_GPU_test=True,complete_array_pairs=120,
    FP64_witnesses=216,parent_ms=t['parent_ms_per_call'],candidate_ms=t['fused_ms_per_call'],
    latency_delta_percent=t['latency_delta_percent'],improving_pairs=0,hashes=33,candidate_private_OFF=True)))
