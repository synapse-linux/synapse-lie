# SPDX-License-Identifier: MIT
"""Publish actual preparation and GPU scopes; retain all measured pairs."""
import csv
import hashlib
import json
from fractions import Fraction
from pathlib import Path

H=Path(__file__).resolve().parent; R=H.parents[2]; P=H.parent/'r708-q8-weight-tile-preparation'
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=read(H/'window-plan.json'); root=H/p['label']; v=read(H/'verification.json')
replay=read(H/'remote-full-array-replay.json'); q=read(root/'independent-review.json')['case_results']['numerical']
a=read(P/'static-audit.json')
assert v['passed'] and v['artifact_hashes_verified']==27 and v['external_passed'] and replay['passed']
assert replay['identical_to_frozen_review'] and replay['artifact_hashes_reverified_after_replay']
assert read(H/'actual-window-driver-result.json')['actual_child_exit_code']==0
assert q['full_rows_FP64_checked']==286720 and q['full_output_pairs']==103
assert a['passed'] and len(a['native_functions_exact'])==96
assert len(read(H/'external-check.json')['scans'])==2
summary={}; rows=[]
for shape,t in q['timing']['consumer'].items():
    pairs=t['all_pairs']; assert len(pairs)==14 and t['measured_pairs']==12
    measured=[x for x in pairs if not x['warmup']]
    n=sum(Fraction(str(x['native_ms']))for x in measured)/len(measured)/96
    c=sum(Fraction(str(x['tile_ms']))for x in measured)/len(measured)/96
    assert abs(float(n)-t['native_ms_per_call'])<1e-14 and abs(float(c)-t['tile_ms_per_call'])<1e-14
    strata={}
    for first in (0,1):
        rr=[x for x in measured if x['first']==first]
        strata['native_first' if first==0 else 'candidate_first']=float((sum(Fraction(str(x['tile_ms']))for x in rr)/sum(Fraction(str(x['native_ms']))for x in rr)-1)*100)
    summary[shape]=dict(native_us=float(n*1000),candidate_us=float(c*1000),latency_delta_percent=float((c/n-1)*100),improving_pairs=sum(x['tile_ms']<x['native_ms']for x in measured),measured_pairs=12,order_latency_delta_percent=strata)
    assert summary[shape]['improving_pairs']==0 and all(x>0 for x in strata.values())
    rows+=pairs
obs=read(root/'case-0-numerical.observations.json')
peaks={k:max(x['sensors'].get(k,0)for x in obs)/1000 for k in ('k10temp/temp1_input','amdgpu/temp1_input')}
release=read(root/'release.json')
receipt=dict(label=p['label'],plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],passed=True,future_grant=False,leases=[],ports=[],lease_policy='owner-waived-five-fds',external_scans=2)
record=dict(passed=True,decision='NUMERICALLY_QUALIFIED_OPERATOR_REGRESSION_BOTH_SHAPES',summary=summary,
    actual_GPU_launch_verified=True,full_output_pairs=103,full_rows_FP64_checked=286720,timed_complete_arrays=168,
    packing_cases=8,encoded_operand_cases=19,changed_input_graph_replays=3,graph_contract=q['graph_contract'],
    numerical_object_recompiled=False,actual_image_sha256=read(H/'build-result.json')['image']['sha256'],
    artifact_hashes_verified=27,exact_saved_CPU_replay=True,reader_negative_controls=read(H/'reader-verification.json')['negative_controls'],
    method_negative_controls=len(read(H/'method-checks.json')['negative_controls']),fresh_state_negative_controls=len(read(H/'freeze-checks.json')['invalid_fresh_states_rejected']),
    GPU_sampled_peak_C=peaks,normal_selected='R654',default_enabled=False,model_caller_connected=False,
    model_inference=False,model_performance_measured=False,quality_assessed=False,MTP_optimization_paused=True,
    receipt=receipt,all_slow_samples_retained=True,no_arbitrary_minimum_gain_threshold=True,
    packing_observations=q['timing']['packing_observations'],packing_in_steady_state_timer=False)
(H/'result.json').write_text(json.dumps(record,indent=2)+'\n')
for name,data in [('Q8-WEIGHT-TILE-COMPONENT-R709-SAMPLES.csv',rows),('Q8-WEIGHT-TILE-COMPONENT-R709-PACKING.csv',q['timing']['packing_observations'])]:
    with(D/name).open('w',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n');w.writeheader();w.writerows(data)
report='''<!-- SPDX-License-Identifier: MIT -->
# R709: actual Q8 eight-block tile GPU tests

The exact R708 object runs on `.157`/gfx1151. Packing preserves original codes
and all half-scale bits. Full numerical arrays, actual graphs/images, saved
CPU replay and retirement pass. Both ordinary-AR shapes are slower in every
measured pair. Keep the private tiled layout OFF; normal R654 is unchanged.
These are complete-operator latencies, not new model PP/TG or task quality.

| K2560, one input row | Native us/call | Tile us/call | Latency change | Faster pairs |
|---|---:|---:|---:|---:|
'''
for m,t in summary.items():report+=f"| M{m} | {t['native_us']:.9f} | {t['candidate_us']:.9f} | +{t['latency_delta_percent']:.9f}% | {t['improving_pairs']}/12 |\n"
report+='\n'
for m,t in summary.items():report+=f"M{m} native-first {t['order_latency_delta_percent']['native_first']:+.9f}%; candidate-first {t['order_latency_delta_percent']['candidate_first']:+.9f}% latency.\n\n"
report+='''Each shape retains14 event pairs: two predeclared warmups and12 measured
pairs, alternating order. Each event covers32 graph replays of three distinct
matrices:96 complete matvecs, after equal128 conditioning graph replays/arm.
Packing, copies, graph creation, archiving and CPU oracles are excluded equally.
No physical-cache, bandwidth ceiling or clock cause is established.
[Every event](Q8-WEIGHT-TILE-COMPONENT-R709-SAMPLES.csv) and
[all separate packing observations](Q8-WEIGHT-TILE-COMPONENT-R709-PACKING.csv).

Packing observations span0.508548-0.524667ms for M16384 and0.433149-0.442749ms
for M13312 over17 actual prepares; these are not repeated latency trials.
The272-byte tile retains eight34-byte original blocks. A future model mirror
would add2038824960B for48 matrices while retaining original weights for
prefill/MTP. This negative instance adds no model allocation or integration.

## Actual numerical and launch tests

- Eight packing-only GPU cases cover1/7/8/9/255/256/257/65536 blocks, partial
  tiles, unused poisoned bytes, guards and immutable source; all65536 original
  half-scale bit patterns, including NaNs/signs, are copied without conversion.
- Ten asymmetric direct matvecs cover both reached M shapes and five patterns:
  mixed finite, signed extremes, sparse, half-subnormal and zero weights.
  Three changed-input graph replays and six distinct timing-bank references
  complete19 finite encoded operand cases.
- All103 full output pairs are bit-exact with guards/inactive rows retained.
  An independent FP64 reader checks all286720 output rows, not just witnesses,
  and rejects19 one-bit defects in the actual saved outputs. All168 complete
  timed arrays reproduce their retained references.
- Five actual graphs bind14 nodes,9 edges and42 pointer arguments, both real
  symbols, distinct loans/outputs and64-thread geometry. Eight invalid actual
  GPU bindings refuse without changing poisoned outputs.
- The exact R708 numerical object is linked without recompilation. All96
  native functions/full metadata remain exact; the loaded98-function module
  adds only the packer and tiled consumer. [Separate CPU/static preparation](Q8-WEIGHT-TILE-PREPARATION-R708.md).

Fixture, frozen reviewer, driver, collector and exact saved CPU replay exit0.
All27 hashes verify;26 metadata/image files are collected locally. Raw arrays
remain remotely retained and hash-bound, outside Git.
'''
report+=f"Compressed raw archive {replay['raw_arrays_bytes']['numerical']}B; frozen uncompressed layout {p['array_archive_uncompressed_bytes']}B.\n\n"
report+=f"The independent reader rejects{record['reader_negative_controls']} synthetic evidence defects. Retained lifecycle helpers pass{record['method_negative_controls']} method/failure/stage and{record['fresh_state_negative_controls']} fresh-state controls.\n\n"
report+='''Initial local failures remain: the composer falsely recognized an existing
sibling conditional as a repeated edit; tile-specific names fix that ambiguity.
The auditor initially omitted compiler-hidden packer arguments, now explicitly
bound in its280-byte ABI. The first fixture compilation retained old planner
signatures and lacked the existing native-wrapper define; its corrected local
build passes. A CPU archive test catches the old ordinal offset before admission.
The first publication command exited2 before its script existed; this corrected
publication is CPU-only. None of those failures started a GPU command.

## Closure and decision

'''
report+=f"Plan `{receipt['plan_sha256']}`; strong `{receipt['strong_sha256']}`; release `{receipt['release_sha256']}` at `{receipt['released_at']}`.\n\n"
report+=f"Sampled whole-fixture CPU/GPU peaks {peaks['k10temp/temp1_input']:.3f}/{peaks['amdgpu/temp1_input']:.3f} C; CPU bound100 C. Sensors are not event-aligned.\n\n"
report+='''Two external scans verify owned PID/start/groups absent, KFD empty, unchanged
boot/model metadata and exact registry/receipt links. Owner-waived leases=[]
and ports=[]; no five-lock or port action is claimed. Scans precede saved CPU
replay; no later live scan is asserted. No job/waiter/reservation/future grant
remains from this scope. No remote build/install/tuning/model hash/conversion,
foreign termination or cleanup occurs.

Every measured pair regresses, without an arbitrary minimum-gain floor.
No unchanged model retry is justified. R366's whole-plane M16384 small positive
remains in its historical mixed-order scope; this distinct tiled-layout result
does not erase it. R702 remains the latest full original-model PP2048/chunk2048/
TG128 comparison through256K. PP2300/ordinary-AR37 remain open; MTP stays paused.
'''
(D/'Q8-WEIGHT-TILE-COMPONENT-R709.md').write_text(report)
validation=R/'docs/development/validation/qwen-q8-weight-tile-component-r709-2026-11-01.json'
validation.write_text(json.dumps(record,indent=2)+'\n')
prep=dict(passed=True,CPU_only=True,GPU_used=False,CTests=5,native_functions_exact=96,
    actual_entry_refusals_per_mode=98,composition_negative_controls=10,all_scale_patterns=65536,
    source_sha256=a['source_sha256'],static_audit_sha256=sha(P/'static-audit.json'),
    model_caller_connected=False,model_performance_measured=False,default_enabled=False,
    later_GPU_followup=str(validation.relative_to(R)),future_grant=False)
vp=R/'docs/development/validation/qwen-q8-weight-tile-preparation-r708-2026-11-01.json'
vp.write_text(json.dumps(prep,indent=2)+'\n')
prep_report='''<!-- SPDX-License-Identifier: MIT -->
# R708: private Q8 tiled-weight preparation

This checkpoint implements and CPU/static-tests lossless eight-block weight
tiles. Its later [actual GPU gate R709](Q8-WEIGHT-TILE-COMPONENT-R709.md) passes
numerics but regresses on both shapes. No model caller/default is connected;
this preparation itself is not a GPU timing or model PP/TG result.

One selected numerical body remains authoritative. A reversible three-anchor
composer changes only weight-address/code/scale loads into a build-local include.
Input loads, original rounded products, ordered FMAs, wave reduction,64-thread
geometry,2560B LDS and one barrier retain their source contract. The canonical
body is not edited or copied persistently.272-byte tiles contain16 original
scale bytes then256 original signed-code bytes, with no requantization, precision
change or model mutation; partial-tile unused bytes retain their poison.

The C17 borrowed-loan policy supports the two reached ordinary-AR non-MTP
K2560/M16384-or13312 shapes. It validates descriptor fields, budget, integer
overflow, spans, alignment and disjointness before enqueue. No allocation,
ownership, CPU forward or stream synchronization occurs in these entries.
Callers must order packing, retain the mirror through graphs and retire users.
No normal model caller uses this private entry.

Five actual CTests pass: reversible composition plus normal and ASan/UBSan/
LeakSanitizer layout and exact-entry checks. An independent inverse maps2255186
bytes across eight partial/full cases and all65536 scale patterns; guards and
poison remain. Each entry-test mode rejects98 invalid bindings, accepts both
shapes, preserves the stream and injected HIP error, and tests non-MTP gating.
Ten missing/ambiguous/repeated composition defects are rejected.

Real C17/C++20/HIP20 gfx1151 objects build. All96 selected native functions and
full metadata are byte-exact against the retained R654 vector image. The tiled
consumer has37 VGPR/13 SGPR versus native36/11; both have2560B LDS,one barrier,
zero scratch/spills and24-byte/three-pointer ABI. The packer has14/7,zero LDS/
scratch,three explicit arguments and recorded compiler-hidden entries in280B.
Static counts are not occupancy, numerical, physical-bandwidth or speed evidence.

R366 used global far code/scale planes: its M16384 small mixed-order positive
and M13312 regression remain. R605 was original-AoS buffer addressing; R106 was
prefill SSM. Their results are not silently transferred to this tiled format.
Local failed compose/auditor attempts, argv/logs and corrections remain. GPU
visibility was masked throughout preparation, CPU bound98 C. R709 records the
actual GPU numerics/timings and private-OFF decision. NormalR654,MTPpaused.
'''
(D/'Q8-WEIGHT-TILE-PREPARATION-R708.md').write_text(prep_report)
(P/'publication-verification.json').write_text(json.dumps(dict(passed=True,static_audit_sha256=sha(P/'static-audit.json'),validation_sha256=sha(vp),report_sha256=sha(D/'Q8-WEIGHT-TILE-PREPARATION-R708.md'),CPU_only=True),indent=2)+'\n')
(H/'publication-verification.json').write_text(json.dumps(dict(passed=True,result_sha256=sha(H/'result.json'),validation_sha256=sha(validation),report_sha256=sha(D/'Q8-WEIGHT-TILE-COMPONENT-R709.md'),exact_Fraction_recomputation=True,separate_shape_order_means=summary),indent=2)+'\n')
current=H.parent/'CURRENT.json'; (H/'CURRENT-before.json').write_bytes(current.read_bytes()); c=read(current)
c.update(latest_completed_block='R709 actual Q8 tile packing/arrays/FP64/graphs/images/replay/retirement pass;M16384 latency+0.338800%,M13312+0.679479%,0/12faster each,both orders worse;privateOFF,normalR654retained.',
    latest_release=receipt,latest_remote_window=receipt,active_gpu_window=None,active_window=None,active_CPU_completion_worker=None,
    optimization_status='active_goal;normalR654selected;latestGPUoperatorR709closed;MTPpaused',
    next='Use current fixed-path cost ledger for a distinct improvement. No unchanged tiledQ8/HCrowpair/fixed6144 retry, new model gain or unmeasured hardware ceiling. NormalR654,MTPpaused,PP2300/AR37open.')
for k in ('next_action','next_available_safe_action'):c[k]=c['next']
c['latest_q8_weight_tile_preparation']=prep; c['latest_q8_weight_tile_GPU_component']=record
current.write_text(json.dumps(c,indent=2)+'\n')
provenance=dict(SPDX_License_Identifier='MIT',source_pin='f783fedb9bea2ec7de941f6da4e02f4a4596b29e',
    ggml_source_pin='5c0e9468378eba6bf3cc1989ff5d62fbbe4d9e3a',parent_provenance=['third_party/gufo/qwen-vector-port.json','third_party/gufo/qwen-q8-k-cooperative.json'],
    source_notice='Original MIT notices retained in vector_math.hpp,third_party/gufo/LICENSE and gufo-NOTICE.',
    source='kernels/hip/qwen_flash/q8_k_cooperative_body.inc',source_sha256=a['source_sha256'],
    adapter='tools/qualification/q8-weight-tile-compose.py',candidate='tools/qualification/q8-weight-tile-probe.hip',
    C17_binding='src/models/qwen_q8_weight_tile.c',target='gfx1151/wave32',regime='ordinary single-row non-MTP AR',
    shape=dict(M=[16384,13312],K=2560,threads=64),model_caller_connected=False,default_enabled=False,
    actual_candidate_GPU_launch_verified=True,GPU_numerically_qualified=True,operator_performance_measured=True,
    model_performance_measured=False,operator_latency_by_shape=summary,preparation=str(vp.relative_to(R)),
    GPU_qualification=str(validation.relative_to(R)),no_model_precision_change=True,no_new_quantization=True)
(R/'third_party/gufo/qwen-q8-weight-tile.json').write_text(json.dumps(provenance,indent=2)+'\n')
print(json.dumps(dict(passed=True,summary=summary,artifact_hashes=27,normal_changed=False,model_test=False)))
