# SPDX-License-Identifier: MIT
"""Publish actual complete SSM timings after exact saved CPU replay and release."""
import csv,hashlib,json,math
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
    with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    p=read(H/'window-plan.json');v=read(H/'verification.json');x=read(H/'external-check.json')
    replay=read(H/'local-full-array-replay.json');root=H/p['label']
    assert v['passed']and v['external_passed']and x['passed']and replay['passed']and replay['identical_to_frozen_review']
    strong=read(root/'strong-closure.json');release=read(root/'release.json');review=read(root/'independent-review.json')
    assert sha(root/'strong-closure.json')==v['strong_sha256']==release['strong_closure_sha256']
    assert sha(root/'release.json')==v['release_sha256']==x['release_sha256']
    assert len(strong['artifact_hashes'])==v['artifact_hashes_verified']==replay['input_artifact_hashes_reverified']
    for name,digest in strong['artifact_hashes'].items():assert sha(root/name)==digest,name
    assert len(x['scans'])==2 and all(not r['kfd']and not r['owned_pids']and not any(r['groups'].values())for r in x['scans'])
    q=review['case_results']['numerical'];t=q['timing']
    assert q['exact_bits']and q['full_array_pairs']==22 and q['fp64_witness_pairs']==44
    assert q['graph_replays']==3 and q['timed_complete_array_comparisons']==48
    assert len(t['pairs'])==8 and sum(not r['warmup']for r in t['pairs'])==6
    orders={}
    for first in (0,1):
        rows=[r for r in t['pairs']if not r['warmup']and r['first']==first];assert len(rows)==3
        a=sum(r['native_ms']for r in rows);b=sum(r['candidate_ms']for r in rows);n=sum(r['calls']for r in rows)
        orders[str(first)]=dict(native_ms_per_call=a/n,candidate_ms_per_call=b/n,latency_delta_pct=(b/a-1)*100)
    rows=[r for r in t['pairs']if not r['warmup']];n=sum(r['calls']for r in rows)
    assert math.isclose(sum(r['native_ms']for r in rows)/n,t['native_ms_per_call'],rel_tol=1e-12)
    assert math.isclose(sum(r['candidate_ms']for r in rows)/n,t['candidate_ms_per_call'],rel_tol=1e-12)
    delta=t['latency_delta_pct'];positive=delta<0
    mixed_order=orders['0']['latency_delta_pct']*orders['1']['latency_delta_pct']<0
    decision=('mixed_order_no_gain_demonstrated_native_retained'if mixed_order else
              'retain_candidate_for_normal_model_gate'if positive else'private_OFF_native_retained')
    peaks={}
    for path in root.glob('*.observations.json'):
        for row in read(path):
            for k,value in row.get('sensors',{}).items():
                if '/temp'in k and k.endswith('_input')and isinstance(value,int):peaks[k]=max(peaks.get(k,-100000),value)
    local_thermal=read(H/'local-replay-thermal/result.json')
    assert local_thermal['child_exit_code']==local_thermal['exit_code']==0
    local_peak=max(local_thermal['peak_c'].values());assert local_peak<=98
    result=dict(passed=True,scope='Complete synthetic original-Q8 SSM projection/convolution plus boundary; not model PP/TG',
        GPU_numerical_qualified=True,full_array_pairs=22,private_full_array_pairs=10,native_tail_controls=6,
        FP64_witness_pairs=44,changed_graph_replays=3,timed_complete_array_comparisons=48,
        timing=t,order_strata=orders,mixed_order=mixed_order,decision=decision,minimum_gain_threshold=None,
        normal_default_changed=False,selected_normal_build='R757',model_inference=False,
        model_performance_assessed=False,quality_assessed=False,operator_performance_assessed=True,
        exact_saved_CPU_replay=True,artifact_hashes_verified=len(strong['artifact_hashes']),
        source_sha256=sha(Path(__file__)),remote_sampled_temperature_mc=peaks,local_replay_peak_c=local_peak,
        plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
        released_at=release['released_at'],two_external_retirement_scans_passed=True,
        raw_arrays_collected_locally=True,owned_GPU_work_remaining=False,future_grant=False)
    (H/'analysis.json').write_text(json.dumps(result,indent=2)+'\n')
    with(D/'SSM-EPILOGUE-VECTOR-OPERATOR-R814.csv').open('w',newline='')as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['round','warmup','first','calls_per_arm',
            'native_ms_total','candidate_ms_total','native_ms_per_call','candidate_ms_per_call','latency_delta_pct'])
        for r in t['pairs']:
            w.writerow([r['timing_round'],str(r['warmup']).lower(),'native'if r['first']==0 else'candidate',r['calls'],
                r['native_ms'],r['candidate_ms'],r['native_ms']/r['calls'],r['candidate_ms']/r['calls'],(r['candidate_ms']/r['native_ms']-1)*100])
    verdict=('The order strata oppose;no isolated benefit is demonstrated. Keep native selected and retain all counterevidence.'if mixed_order else
             'Retain the candidate for separate normal-core/model qualification.'if positive else
             'Keep the native path selected; the private candidate remains OFF.')
    text=f'''<!-- SPDX-License-Identifier: MIT -->
# SSM vector epilogue: complete GPU comparison — R814

Native parity passes. Complete operator latency is **{t['native_ms_per_call']:.9f}
to {t['candidate_ms_per_call']:.9f} ms/call ({delta:+.6f}%)**.
Candidate is faster in {t['improving_pairs']}/6 measured pairs. {verdict}
Normal R757 remains selected; no model PP/TG or task-quality result is inferred.

## Complete numerical and execution evidence

The saved R813 client uses the exact R812 private object and the selected R757
native SSM object. No numerical or host rebuild occurs in R814. Original Q8_0
codes/scales,F16 inputs/reconstruction,ordered F32 WMMA,four-tap F32 rounding,
history/tail semantics,fixed4 grid and160-byte/twelve-argument projection remain.
Only the convolution epilogue's four-vector unroll policy differs.

All 22 complete output pairs and 44 FP64 witness pairs pass, including full guards,
required stores,finite values and boundary/history/tails. Ten pairs from five
2048-row cases use the private candidate; six neighboring row counts are native
controls,not private qualification. Three changed-input graph replays,full
borrowed argument/dependency checks,and48timed complete-array checks pass.
Both actual loaded HSA modules equal their complete expected images;the
extraction sentinel is excluded from the client.

Workload,frozen independent review and driver exit0. All{len(strong['artifact_hashes'])}
collected artifact hashes verify. A separate GPU-masked local CPU replay reads
the complete original array archive and reproduces the exact frozen review,
rehashing every artifact before and after. No benchmark,harness,model state or
numerical tolerance is changed by collection/replay.

## Matched timings and all samples

GPU events include projection/convolution and the boundary kernel. Every arm
executes three complete calls with three distinct weight banks,after24equal
conditioning calls per arm/round. Eight alternating native-first/candidate-first
pairs retain two predeclared warmups and six measured pairs. Copies,archive
writes and numerical checking are outside the timing events. These are complete
operator milliseconds,not model tok/s,physical bandwidth or measured occupancy.

| Round | Warmup | First | Native ms/call | Candidate ms/call | Latency change |
| ---: | :---: | --- | ---: | ---: | ---: |
'''
    for r in t['pairs']:
        text+=f"| {r['timing_round']} | {'yes'if r['warmup']else'no'} | {'native'if r['first']==0 else'candidate'} | {r['native_ms']/r['calls']:.6f} | {r['candidate_ms']/r['calls']:.6f} | {(r['candidate_ms']/r['native_ms']-1)*100:+.6f}% |\n"
    text+=f'''
Native-first mean change: {orders['0']['latency_delta_pct']:+.6f}%;candidate-first:
{orders['1']['latency_delta_pct']:+.6f}%. No slow sample is removed and no
minimum gain threshold is applied. [Exact sample CSV](SSM-EPILOGUE-VECTOR-OPERATOR-R814.csv).

The sign follows the declared order: all three native-first pairs favor the
candidate, while all three candidate-first pairs favor native. This is not a
context/shape envelope that a production selector could use. Preserve both
strata and the candidate as evidence; no unchanged model retry or promotion
follows from this order interaction.

The R812 static audit reduces function code19936to10316bytes and packets3551
to1719,with VGPR211/LDS49152/no-spill unchanged and SGPR23to24. Static exp/rcp
packets128to32represent the retained four-iteration loop,not reduced dynamic
math. This does not establish which hardware effect explains the measured
latency;instruction-cache behavior,stalls,occupancy and physical DRAM traffic
remain unmeasured. The prior R802 selected trace charges this leaf149.622449ms
per2048-token chunk(36calls,10.089214%of the prefill kernel sum).

## Closure and next gate

Plan `{sha(H/'window-plan.json')}`;strong `{v['strong_sha256']}`;
release `{v['release_sha256']}` at `{release['released_at']}`.
Sampled remote CPU/GPU peaks are {peaks.get('k10temp/temp1_input',0)/1000:.3f}/
{peaks.get('amdgpu/temp1_input',0)/1000:.3f} C under the CPU100 C bound; local
complete CPU replay peaks at {local_peak:.3f} C under98 C.
Two external scans verify all owned PID/start/groups absent,KFD empty,unchanged
boot/model metadata and matching registry/receipt links. Owner-waived leases
and ports remain empty;no waived check is claimed. External scans precede the
local CPU replay;no later live scan is implied. No owned GPU workload,model
request,build,installation,tuning,cleanup,normal promotion or future grant remains.

Evidence:`evidence/q2-ar-prefill-recovery-20261019/r811-ssm-epilogue-vector-preparation/`,
`r812-ssm-epilogue-vector-build/`,`r813-ssm-epilogue-vector-link/`,and
`r814-ssm-epilogue-vector-operator/`. Complete arrays,binaries and codeobjects
stay in local evidence,outside Git;compact recipes,receipts and results are kept.
'''
    (D/'SSM-EPILOGUE-VECTOR-OPERATOR-R814.md').write_text(text)
    state=read(E/'CURRENT.json')
    link=E/'r813-ssm-epilogue-vector-link';lp=read(link/'masked-build-plan.json');lv=read(link/'verification.json')
    lr=link/lp['label'];linked=read(lr/'workspace/build/build-receipt.json')
    assert lv['passed']and lv['external_passed']and lv['artifact_hashes_verified']==1021
    link_result=dict(passed=True,label=lp['label'],plan_sha256=sha(link/'masked-build-plan.json'),
        strong_sha256=lv['strong_sha256'],release_sha256=lv['release_sha256'],
        artifact_hashes_verified=1021,external_retirement_passed=True,
        new_numerical_compilations=0,actual_host_compilations=2,actual_new_CTests=1,
        retained_actual_CTests=4,exact_linked_images=linked['exact_linked_images'],
        sentinel_linked=False,binary=linked['binary'],GPU_used=False,model_inference=False,
        normal_default_changed=False,future_grant=False)
    (link/'analysis.json').write_text(json.dumps(link_result,indent=2)+'\n')
    state['latest_build_qualification']=dict(label=lp['label'],
        state='CLOSED_MASKED_HOST_LINK_CHECKER_CTEST_AND_EMBEDDED_IMAGES_PASSED',
        evidence=str((link/'analysis.json').relative_to(R)),analysis_sha256=sha(link/'analysis.json'),
        strong_sha256=lv['strong_sha256'],release_sha256=lv['release_sha256'],
        external_retirement_passed=True,new_numerical_compilations=0,owned_GPU_work_remaining=False)
    state['ssm_epilogue_vector_r813']=dict(evidence=str((link/'analysis.json').relative_to(R)),
        passed=True,new_numerical_compilations=0,actual_host_compilations=2,actual_new_CTests=1,
        sentinel_linked=False,actual_GPU_comparison_completed_in='R814')
    state['ssm_epilogue_vector_r811'].update(
        state='GPU_ARRAYS_GRAPH_IMAGES_AND_EXACT_CPU_REPLAY_PASSED_MIXED_ORDER_NO_PROMOTION',
        latest_evidence=str((H/'analysis.json').relative_to(R)),latest_actual_release_remains='R814')
    runtime=dict(label=p['label'],state='CLOSED_GPU_NUMERICS_GRAPH_LOADED_IMAGES_TIMING_PASSED',
        plan_sha256=result['plan_sha256'],strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
        released_at=release['released_at'],artifact_hashes_verified=len(strong['artifact_hashes']),
        external_retirement_passed=True,actual_GPU_qualification=True,model_inference=False,
        model_performance_measured=False,normal_artifact_promoted=False,future_grant=False,
        keeper=None,server=None,active_commands=[],owned_GPU_work_remaining=False,evidence=str((H/'analysis.json').relative_to(R)))
    for name in ('latest_release','latest_remote_window','latest_window','active_runtime','active_gpu_window',
                 'latest_actual_release','runtime','active_window','latest_operator_qualification'):state[name]=runtime
    state['ssm_epilogue_vector_r814']=dict(evidence=str((H/'analysis.json').relative_to(R)),
        analysis_sha256=sha(H/'analysis.json'),decision=decision,timing=t,order_strata=orders,
        full_array_pairs=22,FP64_witness_pairs=44,exact_CPU_replay=True,normal_default_changed=False)
    state['next']=('Prepare shared normal-core integration of the exact qualified SSM vector-loop object; preserve native fallback and perform one matched original-Q2 model confirmation before normal promotion.'if positive and not mixed_order else
        'Retain all SSM epilogue timings and their order interaction without an unchanged retry. Next audit actual caller/format/route eligibility and shared-C17/capture-context binding of the four positive R806 Q8 cells, then integrate the supported cells; preserve every gain and fallback. R757 remains selected and MTP optimization paused.')
    state['goal_achieved']=False
    (E/'CURRENT.json').write_text(json.dumps(state,indent=2)+'\n')
    print(json.dumps(dict(passed=True,native_ms=t['native_ms_per_call'],candidate_ms=t['candidate_ms_per_call'],
        latency_delta_pct=delta,decision=decision,model_tps_measured=False)))


if __name__=='__main__':main()
