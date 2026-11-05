# SPDX-License-Identifier: MIT
"""Publish all actual Q8 timings only after full-array replay and retirement."""
import csv
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import re

H = Path(__file__).resolve().parent
ROOT = H.parents[2]
B = H.parent / 'r740-q8-subwave-pairs-ordered-build'
D = ROOT / 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
plan = read(H / 'window-plan.json')
run = H / plan['label']
verified = read(H / 'verification.json')
strong, release, external = read(run / 'strong-closure.json'), read(run / 'release.json'), read(H / 'external-check.json')
replay = read(H / 'remote-full-array-replay.json')
assert verified['passed'] and verified['external_passed'] and verified['full_array_CPU_replay']
assert strong['passed'] and release['passed'] and external['passed']
assert sha(run / 'strong-closure.json') == verified['strong_sha256'] == release['strong_closure_sha256']
assert sha(run / 'release.json') == verified['release_sha256'] == external['release_sha256']
assert len(external['scans']) == 2 and all(not x['owned_pids'] and not x['kfd'] and not any(x['groups'].values()) for x in external['scans'])
for name, digest in strong['artifact_hashes'].items():
    if Path(name).name != 'arrays.bin.gz':
        assert sha(run / name) == digest, name
assert replay['passed'] and replay['identical_to_frozen_review'] and replay['artifact_hashes_reverified_after_replay']
assert replay['artifact_hashes_verified'] == strong['artifact_hashes']
review = read(run / 'independent-review.json')
q = review['case_results']['numerical']
assert q['full_output_pairs'] == 103 and q['fp64_witnesses'] == 76 and q['timed_complete_arrays'] == 168
assert q['negative_output_controls'] == 19 and q['changed_graph_inputs_independently_checked']
assert q == replay['full_array_cpu_replay']['case_results']['numerical']
bp = read(B / 'masked-build-plan.json')
brun = B / bp['label']
bv, post = read(B / 'verification.json'), read(B / 'post-release-audit.json')
assert not bv['passed'] and bv['external_passed'] and post['passed'] and post['compile_and_link_passed']
assert post['artifact_hashes_verified'] == 682
assert sha(brun / 'strong-closure.json') == post['strong_sha256']
for name, digest in read(brun / 'strong-closure.json')['artifact_hashes'].items():
    assert sha(brun / name) == digest, name
receipt = read(brun / 'workspace/build-receipt.json')
assert receipt['numerical_translation_units_compiled'] == 1 and not receipt['selected_control_recompiled']
assert q['loaded_codeobjects']['candidate']['expected_sha256'] == receipt['contract']['images']['candidate']['sha256']

csv_path = D / 'Q8-SUBWAVE-PAIRS-COMPONENT-R741-SAMPLES.csv'
columns = ['m','k','timing_round','warmup','first_arm','calls_per_arm','conditioning_replays',
           'native_ms','candidate_ms','native_us_per_call','candidate_us_per_call','latency_delta_percent']
rows, summary = [], {}
for key, timing in q['timing'].items():
    pairs = timing['all_pairs']
    assert len(pairs) == 14 and [r['warmup'] for r in pairs] == [True,True]+[False]*12
    assert timing['measured_pairs'] == 12 and timing['improving_pairs'] == 0
    for pair in pairs:
        assert pair['calls'] == 96 and pair['conditioning_replays'] == 8
        a,b = Decimal(str(pair['native_ms'])), Decimal(str(pair['candidate_ms']))
        rows.append(dict(m=key,k=2560,timing_round=pair['timing_round'],warmup=pair['warmup'],
            first_arm=pair['first'],calls_per_arm=96,conditioning_replays=8,
            native_ms=str(a),candidate_ms=str(b),native_us_per_call=str(a*1000/96),
            candidate_us_per_call=str(b*1000/96),latency_delta_percent=str((b/a-1)*100)))
    measured = pairs[2:]
    a = sum(Decimal(str(x['native_ms'])) for x in measured)/12/96
    b = sum(Decimal(str(x['candidate_ms'])) for x in measured)/12/96
    delta = (b/a-1)*100
    assert abs(float(a)-timing['native_ms_per_call']) < 1e-12
    assert abs(float(b)-timing['candidate_ms_per_call']) < 1e-12
    assert abs(float(delta)-timing['latency_delta_percent']) < 1e-10
    assert all(x['candidate_ms'] > x['native_ms'] for x in measured)
    summary[key] = dict(native_us=float(a*1000),candidate_us=float(b*1000),
        latency_delta_percent=float(delta),improving_pairs=0,measured_pairs=12,
        order_strata=timing['order_strata'])
with csv_path.open('w',newline='') as output:
    writer = csv.DictWriter(output, fieldnames=columns,lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
with csv_path.open(newline='') as source:
    saved = list(csv.DictReader(source))
assert len(saved)==28 and sum(row['warmup']=='False' for row in saved)==24
assert [row['native_ms'] for row in saved] == [row['native_ms'] for row in rows]
assert [row['candidate_ms'] for row in saved] == [row['candidate_ms'] for row in rows]

record = dict(schema='lie.qualification.v1',experiment='R741',passed=True,GPU_used=True,
    numerical_test_passed=True,full_output_pairs=103,fp64_witnesses=76,
    negative_output_controls=19,timed_complete_arrays=168,changed_input_graph_replays=3,
    exact_loaded_modules=q['loaded_codeobjects'], graph_contract=q['graph_contract'],
    timing=summary,all_pairs=q['timing'],all_samples_published=True,
    artifact_hashes_verified=30,full_array_CPU_replay=True,external_retirement_passed=True,
    strong_sha256=verified['strong_sha256'],release_sha256=verified['release_sha256'],
    source_compiler_reassociation_fixed=True,operator_performance_measured=True,
    model_inference=False,model_performance_measured=False,quality_assessed=False,
    performance_accepted=False,normal_default_changed=False,normal_selected='R718',
    MTP_optimization_paused=True,future_grant=False,goal_complete=False,
    decision='Private OFF: both reached shapes slower in every measured pair;no unchanged model retry')
validation = ROOT / 'docs/development/validation/qwen-q8-subwave-pairs-component-r741-2026-11-05.json'
validation.write_text(json.dumps(record,indent=2)+'\n')
report = D / 'Q8-SUBWAVE-PAIRS-COMPONENT-R741.md'
table = '\n'.join(f"| {k} | {v['native_us']:.6f} | {v['candidate_us']:.6f} | +{v['latency_delta_percent']:.6f}% | 0/12 |" for k,v in summary.items())
report.write_text('''<!-- SPDX-License-Identifier: MIT -->
# R741: corrected Q8 passes full GPU checks, but both shapes are slower

The current two-row/one-wave candidate has now been compiled and tested on
gfx1151. All numerical,full-array,FP64,guard,changed-input graph and actual
loaded-image checks pass. It is slower in every measured pair for both reached
shapes,so it remains private OFF. Normal R718 stays selected;MTP stays paused.

| Output rows M, K2560 | Native us/call | Candidate us/call | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
'''+table+'''

These are complete isolated Q8 operator times,not model PP/TG. Both shapes
use original Q8_0 weights,Q8_1 activations,F32 output and singleton ordinary AR.
R735 remains the latest completed original-model corpus-walk benchmark. No
new model test or speedup is claimed for this regressing Q8 variant.

## Actual correctness and timing protocol

- 13 numerical cases,103 complete output pairs and19 encoded operand cases.
- 76 independent FP64 witnesses,19 negative-output controls and intact guards.
- Three changed-input graph replays;five captured graphs,14 nodes,nine edges
  and42 actual pointer arguments checked. Actual candidate block32/two rows
  and native block64/one row are verified before adapting the graph reader.
- 168 timed complete arrays checked. All actual loaded bytes match their two
  expected full images,including the unchanged96-function native module.
- Per shape,two predeclared warmup pairs followed by12 measured pairs,
  alternating arm order. Each arm has equal eight graph-conditioning replays,
  then32 three-bank graph replays/96 complete calls timed by GPU events.
  Copies,archives and numerical oracle work lie outside those events.
- All28 pairs,including warmups and every slow sample,are published in
  [the complete CSV](Q8-SUBWAVE-PAIRS-COMPONENT-R741-SAMPLES.csv).
  Both arm-order strata regress for each shape;no context cutoff or gain floor.

The same hash-bound saved arrays are independently replayed on CPU after
release. All30 strong-artifact hashes are verified before and after that
replay;29 metadata/image artifacts are local and the full raw array archive
remains on .157 outside Git. No model payload is read or changed.

## Source correction and build failure retained

R739 had4320/16384 differing values because the compiler reassociated the
last three F32 additions. R740 compiles the correction that materializes both
final partials before adding them. Native bytes,products,FMA order and output
precision remain unchanged. R741 now passes the complete exact-output gate.

R740 compiles one candidate numerical TU and links the client using the exact
selected native object. Five actual reader/CLI/graph CTests,including
ASan/UBSan/LSan,pass. Its frozen reviewer exits1 because this author left a
stale `build` pathname where the actual directory is `client-build`.
The original failed review/window remains exit1. A separate saved-data audit
verifies682 artifact hashes,all five structured JUnit records,complete linked
images,metadata,and every reached instruction byte,without recompilation or
GPU execution. That audit qualifies the artifact for the fresh R741 scope;
it does not relabel R740 as a passed window.

The actual candidate has91 VGPR,zero LDS,zero barriers andzero spills;native
has36 VGPR,2560 bytes LDS andone barrier. Removing the barrier did not improve
this measured operator. These static resource differences do not prove the
performance cause;no occupancy or physical DRAM-bandwidth claim is made.

## Closed scope and remaining work

- [x] Compile corrected source and bind its exact object/images into the client.
- [x] Full GPU numerical,FP64,guard,graph and loaded-image qualification.
- [x] Both shapes measured in both orders;all samples and losses retained.
- [x] Exact saved CPU replay,receipt verification andtwo external retirement scans.
- [x] Keep the slower candidate excluded;preserve the R739/R740 failures.
- [ ] Broader PP2300/ordinary-AR37 optimization remains open. This negative
  does not warrant an unchanged model run or an automatic selector.

No build/install/tuning,model access,cleanup or second workload occurs in
R741. CPU100C bound,owner-waived leases=[]/ports=[],bounded keeper and owned
groups only. Both external scans find owned PID/start/groups absent,KFD empty,
boot/model metadata unchanged and receipt/registry links exact. No lock or
port scan is claimed under the waiver;no owned job or future grant remains.

'''+f"Plan `{sha(H/'window-plan.json')}`. Strong `{verified['strong_sha256']}`.\nRelease `{verified['release_sha256']}` at `{release['released_at']}`.\n")
state_path=H.parent/'CURRENT.json'
state=read(state_path)
state.setdefault('historical_latest_release_before_R741',state['latest_release'])
latest=dict(label=plan['label'],plan_sha256=sha(H/'window-plan.json'),
    strong_sha256=verified['strong_sha256'],release_sha256=verified['release_sha256'],
    released_at=release['released_at'],passed=True,retirement_passed=True,
    actual_launch_exit=0,GPU_used=True,leases=[],ports=[],lease_policy='owner-waived-five-fds',
    external_scans=2,future_grant=False,verification=str((H/'verification.json').relative_to(ROOT)),
    external_verification=str((H/'external-check.json').relative_to(ROOT)))
state['latest_release']=state['latest_remote_window']=latest
state['owned_gpu_work_remaining']=False
state['optimization_status']='active_goal;R741_corrected_Q8_operator_test_complete_and_released;candidate_slower_OFF;normalR718selected;MTPpaused'
state['latest_completed_block']='R740 corrected compile/client-five-CTest pass;frozen review-path failure retained,independent682hash artifact audit passes. R741 full GPU103pairs/76FP64/graphs/modules/timings/30hashes/exact CPUreplay/two external scans pass. Candidate slower5.837054%/6.330370%,0/24fasterpairs;privateOFF,normalR718 selected.'
state['latest_q8_subwave_GPU_result']=dict(label='R741',passed=True,actual_GPU_test=True,
    qualified_cases=13,measured_pairs=24,qualified_array_pairs=103,timing=summary,
    performance_accepted=False,default_enabled=False,record=str(validation.relative_to(ROOT)),report=str(report.relative_to(ROOT)))
state['latest_q8_subwave_preparation'].update(label='R740/R741 corrected compiled and GPU tested',
    state='GPU_CORRECT_OPERATOR_SLOWER_PRIVATE_OFF',HIP_compiled=True,current_source_HIP_compiled=True,
    GPU_used=True,report=str(report.relative_to(ROOT)),verification=str(validation.relative_to(ROOT)))
state['next']=state['next_action']='Continue existing P01/P05 measured dominant-cost work with a distinct hypothesis. R741 subwave Q8 is correct but loses both shapes/all24pairs:keep it OFF,no unchanged model retry. R735 latest model throughput;normalR718 selected,MTP paused.'
state_path.write_text(json.dumps(state,indent=2)+'\n')
provenance_path=ROOT/'third_party/gufo/qwen-q8-subwave-pairs.json'
provenance=read(provenance_path)
provenance.update(HIP_compiled=True,current_source_HIP_compiled=True,GPU_numerics_verified=True,
    operator_performance_measured=True,model_performance_measured=False,model_selector=False,default_enabled=False,
    candidate_image_sha256=q['loaded_codeobjects']['candidate']['expected_sha256'],
    last_GPU_test='R741 complete numerical pass;both operator shapes slower in every measured pair',
    last_GPU_test_qualification=str(validation.relative_to(ROOT)),last_GPU_test_qualification_sha256=sha(validation),
    current_source_correction='Both final F32 partials materialized;corrected HIP compiled and full GPU exact-output gate passed.',
    actual_runtime_caller='Private qualification C entry executed by R741;no normal/model selector.',
    corrected_build_audit=str((B/'post-release-audit.json').relative_to(ROOT)),
    corrected_build_frozen_review_exit_code=1)
provenance_path.write_text(json.dumps(provenance,indent=2)+'\n')
(H/'publication-verification.json').write_text(json.dumps(dict(passed=True,
    full_saved_replay_identical=True,artifact_hashes_verified=30,build_artifact_hashes_verified=682,
    complete_CSV_pairs=28,measured_CSV_pairs=24,all_slow_samples_retained=True,
    CSV_sha256=sha(csv_path),validation_sha256=sha(validation),no_model_speed_claim=True,
    frozen_build_review_failure_preserved=True,normal_default_changed=False,future_grant=False),indent=2)+'\n')
print(json.dumps(dict(passed=True,GPU_numerics=True,operator_timing=summary,
    selected='R718',model_test=False,goal_complete=False)))
