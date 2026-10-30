# SPDX-License-Identifier: MIT
"""Publish complete IQ2 operator evidence; no model-throughput extrapolation."""
import base64
import csv
import datetime
import hashlib
import importlib.util
import json
import math
from pathlib import Path

H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda path:json.loads(Path(path).read_text())
def sha(path):
    with Path(path).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(path,value):
    with path.open('x')as f:f.write(json.dumps(value,indent=2)+'\n')

def main():
    p=read(H/'window-plan.json');run=H/p['label'];v=read(H/'verification.json')
    strong,release,review=[read(run/n)for n in ['strong-closure.json','release.json','independent-review.json']]
    external=read(H/'external-check.json');driver=read(H/'actual-window-driver-result.json');replay=read(H/'remote-full-array-replay.json')
    assert v['passed']and review['passed']and strong['passed']and release['passed']and external['passed']
    assert driver['actual_child_exit_code']==0 and not driver['timeout']and driver['error']is None
    assert strong['independent_review_exit_code']==0 and [x['actual_exit_code']for x in strong['commands']]==[0]*9
    assert sha(H/'window-plan.json')==review['plan_sha256']==strong['plan_sha256']==release['plan_sha256']
    assert v['strong_sha256']==sha(run/'strong-closure.json')==release['strong_closure_sha256']
    assert v['release_sha256']==sha(run/'release.json')==external['release_sha256']
    assert len(external['scans'])==2 and all(not x['kfd']and not x['owned_pids']and not any(x['groups'].values())for x in external['scans'])
    assert replay['passed']and replay['identical_to_frozen_review']and replay['artifact_hashes_reverified_after_replay']
    assert replay['artifact_hashes_verified']==strong['artifact_hashes']and v['full_array_CPU_replay']
    assert read(H/'remote-full-array-replay-exit.json')['actual_exit_code']==0
    assert review['raw_full_array_records']==24 and review['complete_mixed_array_pairs']==1740
    assert review['encoded_FP64_witnesses']==6528 and review['explicit_arguments']==9216
    assert review['actual_binding_refusals']==84 and review['changed_input_graph_replays']==12
    assert len(replay['raw_arrays'])==5 and not v['raw_arrays_collected_locally']
    for name,digest in strong['artifact_hashes'].items():
        if not name.endswith('/arrays.bin.gz'):assert sha(run/name)==digest,name
    for name,digest in p['staged_sha256'].items():assert sha(R/p['local_inputs'][name])==digest,name
    for group in ['source_sha256','analysis_source_sha256']:
        for name,digest in p[group].items():assert sha(R/name)==digest,name
    current=read(E/'CURRENT.json');assert current['selected_build']=='build/q2-ssm-q8-buffer-normal-r584'
    for value in current['selected_normal_build']['binaries'].values():assert sha(R/value['path'])==value['sha256']
    source=R/'tools/qualification/review-iq2-real-route.py'
    spec=importlib.util.spec_from_file_location('unchanged_iq2_timing_reader',source)
    reader=importlib.util.module_from_spec(spec);spec.loader.exec_module(reader)
    samples=[];timings={};decisions={};profiles=[]
    for mode in ['global32','buffer32']:
        group=review['modes'][mode];assert group['passed']and set(group['cases'])=={'gather0','gather1'}
        timings[mode]={}
        for gather,case in group['cases'].items():
            path=run/p['child_plans'][mode]['label']/gather/'fixture.jsonl'
            logs=[json.loads(line)for line in path.read_text().splitlines()]
            timing=reader.timings(logs);assert timing==case['timing']
            measured=timing['samples'][2:];assert len(measured)==6
            for field in ['native_ms','candidate_ms']:assert math.isclose(sum(row[field]for row in measured)/6,timing[field],rel_tol=1e-14)
            strata={}
            for order in ['AB','BA']:
                rows=[row for row in measured if row['order']==order];assert len(rows)==3
                strata[order]=100*(sum(row['candidate_ms']for row in rows)/sum(row['native_ms']for row in rows)-1)
            timings[mode][gather]=dict(timing,order_strata_latency_delta_percent=strata)
            for row in timing['samples']:
                samples.append(dict(mode=mode,gather=gather,**{k:row[k]for k in ['sample','warmup','order','native_ms','candidate_ms']},latency_delta_percent=100*(row['candidate_ms']/row['native_ms']-1)))
        useful=all(t['latency_delta_percent']<0 and all(x<0 for x in t['order_strata_latency_delta_percent'].values())for t in timings[mode].values())
        negative=all(t['latency_delta_percent']>0 and all(x>0 for x in t['order_strata_latency_delta_percent'].values())for t in timings[mode].values())
        decisions[mode]='COMPONENT_POSITIVE_MODEL_GATE_PENDING'if useful else'COMPONENT_REGRESSION_PRIVATE_OFF'if negative else'MIXED_COMPONENT_RETAINED_PRIVATE_ONLY'
        for name,profile in group['profiles'].items():
            ledger=profile['ledger'];assert ledger['passed']and ledger['closure_residual_ns']==0
            profiles.append(dict(mode=mode,profile=name,**ledger))
    assert len(samples)==32 and sum(not x['warmup']for x in samples)==24
    temperatures={}
    for path in run.glob('*.observations.json'):
        for row in read(path):
            for key,value in row['sensors'].items():
                if key.startswith(('k10temp/temp','amdgpu/temp'))and key.endswith('_input'):temperatures[key]=max(temperatures.get(key,-100),value/1000)
    assert all(value<=100 for key,value in temperatures.items()if key.startswith('k10temp/'))
    base=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates';report=base/'IQ2-WEIGHT-ADDRESS-R587.md';table=base/'IQ2-WEIGHT-ADDRESS-R587-SAMPLES.csv'
    with table.open('x')as f:
        out=csv.DictWriter(f,fieldnames=list(samples[0]),lineterminator='\n');out.writeheader();out.writerows(samples)
    lines=['<!-- SPDX-License-Identifier: MIT -->','# Original-IQ2 address delivery — R587','',
        'Exact R582global32/buffer32 numerical objects with unchanged BN128control',
        'and BN64tails. Original66-byte IQ2values,K16/WMMA/F32/SwiGLU,activation,',
        'masks/row order and barriers stay. No new quantization or precision narrowing.',
        'The scalar64-bit expert base and bounded32-bit offsets change address delivery only.','',
        '| Address mode | Gather | Native ms | Candidate ms | Latency change | Faster pairs | AB change | BA change |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for mode,cases in timings.items():
        for gather,t in cases.items():lines.append(f"| {mode} | {gather} | {t['native_ms']:.6f} | {t['candidate_ms']:.6f} | {t['latency_delta_percent']:+.6f}% | {t['favorable_pairs']}/6 | {t['order_strata_latency_delta_percent']['AB']:+.6f}% | {t['order_strata_latency_delta_percent']['BA']:+.6f}% |")
    lines+=['','Each observation is the complete48mixed-operator/96kernel eager stream-sync',
        'latency with separate banks,including unchanged tails. Two conditioning',
        'passes and three repeats/arm;retain two declared warm and six measured',
        'balanced AB/BApairs. These are operator milliseconds,not model tokens/s.',
        '[All32warm/measured pairs](IQ2-WEIGHT-ADDRESS-R587-SAMPLES.csv). No gain floor.','',
        '## Full qualification','',
        '24raw guarded records observe every original scale/code group across eight',
        'even alignments/three readers and all65536half-scale bit patterns. Four',
        'complete mixed cases retain1740full output/reference pairs,6528encoded FP64',
        'witnesses,12changed-input graph replays and84invalid enqueues. Actual four',
        'graphs bind768nodes/9216arguments/764edges. All complete loaded images match.',
        'Original full numerical/graph/timing readers are unchanged. Separate profiles',
        'check each192kernel pass and exactly close wide+tail+gap/span deltas.',
        'Profiles are not throughput samples;no measured DRAM/occupancy cause is claimed.','',
        '## Decisions','']
    for mode,decision in decisions.items():lines.append(f'- {mode}: `{decision}`. Both gather/order strata remain explicit.')
    lines+=['','A component positive requires a later shared-model caller and matched',
        'PP2048/chunk2048/TG128 qualification. No private result selects a product.',
        'NormalR584stays selected;MTPpaused,no new model-quality/PP/TG claim.','',
        f"All9commands/frozen review/keeper exit0,{v['artifact_hashes_verified']}hashes and exact full saved-array CPUreplay pass.",
        'Five full compressed raw archives remain hash-verified on .157;metadata is',
        'collected locally,no local raw-array-copy claim. Two external owned PID/start/',
        'group scans,KFD/boot/modelstat/registry linkage pass before CPUreplay.',
        'No additional post-replay external scan is claimed. Leases=[]under owner',
        'waiver,no lock/port operation or futuregrant. No remote build/install/',
        'tuning/foreign cleanup or model payload access. CPU100C.',
        f"Thermal peaks: `{json.dumps(temperatures,sort_keys=True)}`.",
        f"Strong`{v['strong_sha256']}`;release`{v['release_sha256']}`.",'']
    with report.open('x')as f:f.write('\n'.join(lines))
    record=dict(schema='synapse-lie.iq2-weight-address-component.v1',passed=True,label=p['label'],plan_sha256=sha(H/'window-plan.json'),
        numerical_qualification_passed=True,decisions=decisions,timings=timings,profile_ledgers=profiles,
        counts={key:review[key]for key in ['raw_full_array_records','complete_mixed_array_pairs','encoded_FP64_witnesses','actual_graphs','actual_graph_nodes','explicit_arguments','graph_edges','changed_input_graph_replays','actual_binding_refusals']},
        raw_archives=replay['raw_arrays'],artifact_hashes_verified=v['artifact_hashes_verified'],exact_saved_CPU_replay=True,
        raw_arrays_retained_remote=True,raw_arrays_collected_locally=False,all_warm_and_slow_samples_retained=True,
        original_frozen_review_exit=0,whole_keeper_exit=0,strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
        external_two_scans_before_replay=True,external_postreplay_scan_claimed=False,thermal_peaks_C=temperatures,CPU_limit_C=100,
        numerical_objects_recompiled=False,numerical_oracle_relaxed=False,model_inference=False,model_throughput_assessed=False,
        quality_assessed=False,normal_default_changed=False,MTP_optimization_paused=True,minimum_gain_cutoff=None,
        original_formats_and_values_preserved=True,leases=[],lease_policy=p['lease_policy'],future_grant=False,
        report=str(report.relative_to(R)),sample_CSV=str(table.relative_to(R)),published_sha256={str(path.relative_to(R)):sha(path)for path in [report,table]},publisher_sha256=sha(Path(__file__)))
    receipt=R/'docs/development/validation/qwen-iq2-weight-address-component-2026-10-30.json';put(receipt,record)
    finished=dict(label=p['label'],plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],workload_passed=True,independent_retirement_verified=True,actual_launch_exit=0,external_passed=True,status='IQ2_COMPLETE_NUMERICAL_OPERATOR_QUALIFICATION_CLOSED')
    current.update(active_gpu_window=None,active_runtime=None,owned_gpu_work_remaining=False,
        latest_release=finished,latest_actual_release=finished,latest_remote_window=finished,
        latest_completed_block='R587full original-IQ2 address qualification and independent saved-array replay closed;normalR584unchanged',
        last_completed_block='R587raw/full mixed GPUqualification complete',current_goal_turn_classification='progress: exact IQ2 GPUbytes/numerics/graphs/images/full operator timing and saved-array replay completed',
        current_work='R587complete;review per-mode signed operator decisions before any model admission;normalR584selected,MTPpaused.',
        next_action='Preserve all signed samples;only useful qualified address modes proceed to actual shared-model integration and matched PP2048/TG128. No unchanged negative retry.')
    current['r587']=dict(status=finished['status'],receipt=str(receipt.relative_to(R)),sha256=sha(receipt),decisions=decisions,GPU_used=True,model_inference=False,normal_selected_artifact_changed=False)
    (E/'CURRENT.json').write_text(json.dumps(current,indent=2)+'\n')
    put(H/'result-sources.raw.json',{str(path.relative_to(R)):dict(sha256=sha(path),base64=base64.b64encode(path.read_bytes()).decode())for path in H.glob('*.py')})
    put(H/'result-logs.raw.json',{str(path.relative_to(H)):dict(sha256=sha(path),base64=base64.b64encode(path.read_bytes()).decode())for path in H.rglob('*')if path.is_file()and path.suffix in ['.log','.stderr']})
    print(json.dumps(dict(passed=True,decisions=decisions,timings={m:{g:dict(native_ms=t['native_ms'],candidate_ms=t['candidate_ms'],latency_delta_percent=t['latency_delta_percent'],favorable_pairs=t['favorable_pairs'])for g,t in x.items()}for m,x in timings.items()},receipt=str(receipt.relative_to(R)))))

if __name__=='__main__':main()
