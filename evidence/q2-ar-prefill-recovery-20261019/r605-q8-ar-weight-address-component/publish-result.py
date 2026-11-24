# SPDX-License-Identifier: MIT
"""Publish actual component measurements without promoting a slower variant."""
import csv,hashlib,io,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];Q=H.parent/'r604-q8-ar-weight-address-qualifier'
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
p=read(H/'window-plan.json');root=H/p['label'];review=read(root/'independent-review.json')
v=read(H/'verification.json');external=read(H/'external-check.json');replay=read(H/'remote-full-array-replay.json')
assert v['passed']and v['full_array_CPU_replay']and external['passed']and replay['passed']
assert v['actual_launch_exit']==read(H/'actual-window-driver-result.json')['actual_child_exit_code']==0
assert not read(H/'actual-window-driver-result.json')['timeout']
assert v['artifact_hashes_verified']==50 and replay['identical_to_frozen_review']
assert replay['artifact_hashes_reverified_after_replay']and len(external['scans'])==2
assert all(not s['kfd']and not s['owned_pids']and not any(s['groups'].values())for s in external['scans'])
assert p['leases']==[]and p['ports']==[]and p['lease_policy']=='owner-waived-five-fds'
assert sha(root/'strong-closure.json')==v['strong_sha256']and sha(root/'release.json')==v['release_sha256']
assert review['passed']and review['raw_byte_cases']==8 and review['full_array_pairs']==103 and review['encoded_FP64_witnesses']==76
assert replay['full_array_cpu_replay']=={k:review[k]for k in replay['full_array_cpu_replay']}
timing=review['case_results']['numerical']['timing'];assert set(timing)=={'16384','13312'}
assert all(t['improving_pairs']==0 and t['measured_pairs']==12 and all(s['latency_delta_percent']>0 for s in t['order_strata'])for t in timing.values())
peaks={}
for f in root.glob('*.observations.json'):
    for x in read(f):
        for k,val in x.get('sensors',{}).items():
            if k.endswith('_input')and 'temp' in k:
                peaks[k]=max(peaks.get(k,-100000),int(val))
build=read(Q/'build-result.json');assert build['passed']and build['numerical_object_unchanged']and not build['numerical_object_recompiled']
assert sha(R/build['numerical_object']['path'])==build['numerical_object']['sha256']
prep=dict(schema='lie.qwen.q8-ar-weight-address-qualifier.v1',**build,
    build_proof_sha256=sha(Q/'build-result.json'),CPU_raw_protocol=read(Q/'CPU-raw-protocol.json'),
    original_numeric_oracles_unchanged=True,actual_GPU_evidence='qwen-q8-ar-weight-address-component-2026-10-30.json',
    provenance='Shared original numerical body and retained Gufo-derived Q8 qualification; upstream licenses/pins retained in those source files. New raw transport/oracle and host harness are MIT.',
    selected='R584')
put(R/'docs/development/validation/qwen-q8-ar-weight-address-qualifier-2026-10-30.json',prep)
result=dict(schema='lie.qwen.q8-ar-weight-address-component.v1',passed=True,
    plan_sha256=sha(H/'window-plan.json'),run=p['label'],actual_GPU_workload_exit=0,
    frozen_review_exit=0,exact_saved_CPU_replay=True,artifact_hashes_verified=50,
    raw_byte_cases=8,raw_integer_packets=2624000,raw_code_words=5248000,scale_bit_patterns_per_raw_case=65536,
    full_array_pairs=103,encoded_operand_cases=19,FP64_witnesses=76,timed_complete_arrays=168,
    graphs=5,graph_nodes=14,graph_edges=9,graph_pointer_arguments=42,changed_input_replays=3,
    actual_loaded_complete_module_sha256=build['binaries']['numerical']['image']['sha256'],
    numerical_object=build['numerical_object'],numerical_object_recompiled=False,
    timing=timing,all24_measured_pairs_slower=True,new_precision_narrowing=False,
    decision='Private variant stays OFF for both measured shapes; preserve the exact qualified negative. No unchanged model retry or post-hoc context selector.',
    actual_model_inference=False,actual_model_PP_TG_measured=False,quality_assessed=False,
    selected='R584',normal_default_changed=False,MTP_paused=True,
    strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=read(root/'release.json')['released_at'],
    external_two_scans_passed=True,external_scans_precede_CPU_replay=True,
    model_metadata_unchanged=external['model_metadata_unchanged'],leases=[],ports=[],lease_policy=p['lease_policy'],
    waived_locks_or_ports_claimed_checked=False,observed_temperature_peak_mC=peaks,CPU_limit_C=100,
    no_owned_GPU_work_remaining=True,future_grant=False,goal_complete=False)
put(H/'result.json',result)
put(R/'docs/development/validation/qwen-q8-ar-weight-address-component-2026-10-30.json',result)
out=io.StringIO();w=csv.writer(out,lineterminator='\n');w.writerow(['M','K','round','warmup','first_arm','calls_per_arm','conditioning_replays','native_ms','candidate_ms'])
for m,t in timing.items():
    for x in t['all_pairs']:w.writerow([m,2560,x['timing_round'],x['warmup'],x['first'],x['calls'],8,x['native_ms'],x['paired_ms']])
(D/'Q8-AR-WEIGHT-ADDRESS-R605-SAMPLES.csv').write_text(out.getvalue())
rows='\n'.join(f"| {m} | {t['native_ms_per_call']:.9f} | {t['paired_ms_per_call']:.9f} | +{t['latency_delta_percent']:.4f}% | 0/12 |"for m,t in timing.items())
(D/'Q8-AR-WEIGHT-ADDRESS-R605.md').write_text('''<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 AR weight-address GPU result — R605

The actual GPU correctness gate passes. The buffer-address candidate is slower
for both reached shapes and stays OFF. R584 remains selected; MTP stays paused.
This is a full-operator measurement, not a model PP/TG or task-quality result.

| M, K=2560 | Native ms/call | Candidate ms/call | Latency change | Favorable pairs |
|---:|---:|---:|---:|---:|
'''+rows+'''

Each shape has 14 alternating AB/BA rounds: two declared warmups and 12 measured
pairs. Every arm times 96 complete calls using three distinct weight banks and
eight equal conditioning graph replays. All samples, including warmups, remain
in [the CSV](Q8-AR-WEIGHT-ADDRESS-R605-SAMPLES.csv). Candidate latency increases
in both order strata for both shapes; none of the 24 measured pairs improves.
No gain threshold, context cutoff or unchanged full-model retry is used.

The exact retained R603 numerical object is linked without recompilation. Its
whole 97-function image is verified in the executable and in loaded storage.
Original 34-byte Q8_0 weights, Q8_1 inputs, DP4A, F32 products, ordered FMA,
butterfly and barrier remain. The candidate adds no quantization or mirror.
Static 182 versus 175 packets is compatible with the observed cost but does not
prove its cause; no bandwidth ceiling or occupancy claim follows.

GPU checks include eight integer transport cases, 2,624,000 packets and all
65,536 scale bit patterns per case, four source alignments at both shapes,
complete guards and last-row addresses. The numerical fixture checks 103 full
output pairs, 19 encoded operand cases, 76 FP64 witnesses, 168 timed output
arrays, 21 refused bindings and three changed-input replays. Five actual graphs
bind 14 nodes, nine edges and 42 pointer arguments to the expected symbols.
These synthetic scale patterns are raw bits; they are not model quality tests.

Both commands, masked preflights, frozen review and driver exit 0. All 50
artifacts are rehashed and the exact saved full-array review replays on CPU.
Large arrays remain in the owned remote evidence; small proofs are collected.
Two external scans verify owned PID/start/groups absent, KFD empty, unchanged
model metadata and the exact registry/closure/release link. Those scans precede
CPU replay. Locks and ports were owner-waived and were not checked or claimed.
No model payload hash, remote build, install, tuning or foreign cleanup occurs.

[Result receipt](../../../../../development/validation/qwen-q8-ar-weight-address-component-2026-10-30.json).
[Qualifier preparation](../../../../../development/validation/qwen-q8-ar-weight-address-qualifier-2026-10-30.json).
''')
current=H.parent/'CURRENT.json';x=read(current)
for k in('active_gpu_window','active_runtime'):x[k]=None
x['latest_release']=dict(label=p['label'],plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],passed=True,external_passed=True,exact_CPU_replay=True,artifact_hashes_verified=50,future_grant=False)
for k in('latest_actual_release','latest_remote_window','latest_window'):x[k]=x['latest_release']
x['r604']=dict(receipt='docs/development/validation/qwen-q8-ar-weight-address-qualifier-2026-10-30.json',CPU_only_preparation=True,immutable_numerical_object=True)
x['r605']=dict(receipt='docs/development/validation/qwen-q8-ar-weight-address-component-2026-10-30.json',actual_GPU_test=True,passed=True,decision='both measured shapes slower;OFF',latency_change_percent={m:t['latency_delta_percent']for m,t in timing.items()})
for k in('latest_completed_block','last_completed_block'):x[k]='R605 actual Q8 AR component comparison closed;correct but both shapes slower,private OFF'
x['owned_gpu_work_remaining']=False;x['goal_achieved']=False;x['goal_complete']=False
x['next_action']='Return to measured dominant-family evidence and concrete instruction/data-delivery deficit;no unchanged R603/R605 retry. R584selected,MTPpaused;2300PP/37AR and broader P01/P05 remain open.'
x['next_available_safe_action']=x['next_action'];x['next']=x['next_action'];put(current,x)
print(json.dumps(dict(passed=True,actual_GPU_result=True,timing={m:dict(native_ms=t['native_ms_per_call'],candidate_ms=t['paired_ms_per_call'],latency_percent=t['latency_delta_percent'])for m,t in timing.items()},selected='R584',candidate='OFF')))
