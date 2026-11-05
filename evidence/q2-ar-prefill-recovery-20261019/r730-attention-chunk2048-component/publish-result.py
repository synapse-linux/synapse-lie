# SPDX-License-Identifier: MIT
"""Publish every actual operator cell; do not pool masks or fit a context cutoff."""
import csv,hashlib,json
from fractions import Fraction
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
def sha(p):
 with p.open('rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json');replay=read(H/'remote-full-array-replay.json')
review=read(root/'independent-review.json');q=review['case_results']['numerical'];ext=read(H/'external-check.json');driver=read(H/'actual-window-driver-result.json')
assert v['passed']and v['external_passed']and v['artifact_hashes_verified']==37 and replay['passed']and ext['passed']
assert replay['identical_to_frozen_review']and replay['artifact_hashes_reverified_after_replay']and driver['actual_child_exit_code']==0 and not driver['timeout']and driver['error']is None
assert q['full_output_elements']==176615424 and q['full_output_pairs']==29 and q['log']['changed_input_graph_replays']==9
rows=q['log']['timings'];assert len(rows)==96;cells=[];F=lambda x:Fraction(str(x));specs={s['index']:s for s in q['arrays']['records']}
for index in sorted({x['index']for x in rows}):
 events=[x for x in rows if x['index']==index];assert len(events)==12 and all(x['warmup']==(i<4)for i,x in enumerate(events))
 native=sum(F(x['hip_ms'])for x in events[4:]if x['arm']==4)/4;candidate=sum(F(x['hip_ms'])for x in events[4:]if x['arm']==1)/4
 pairs=[]
 for j in (4,6,8,10):
  pair=events[j:j+2];a=next(x for x in pair if x['arm']==4);b=next(x for x in pair if x['arm']==1)
  pairs.append(dict(first=pair[0]['arm'],latency_delta_percent=float((F(b['hip_ms'])/F(a['hip_ms'])-1)*100)))
 strata={name:float((sum(F(events[i]['hip_ms'])for i in bb)/sum(F(events[i]['hip_ms'])for i in aa)-1)*100)for name,aa,bb in [('AB',[4,8],[5,9]),('BA',[7,11],[6,10])]}
 s=specs[index];cells.append(dict(index=index,context=s['start']+s['rows'],mask='retained-actual-ordinal0'if index%2 else'identical',native_ms=float(native),candidate_ms=float(candidate),latency_delta_percent=float((candidate/native-1)*100),order_delta_percent=strata,pairs=pairs,improving_pairs=sum(x['latency_delta_percent']<0 for x in pairs)))
assert len(cells)==8
with(D/'ATTENTION-CHUNK2048-R730-SAMPLES.csv').open('w',newline='')as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
release=read(root/'release.json');obs=read(root/'case-0-numerical.observations.json')
peaks={key:max(x['sensors'].get(key,0)for x in obs)/1000 for key in ['k10temp/temp1_input','amdgpu/temp1_input']}
receipt=dict(label=p['label'],plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],released_at=release['released_at'],passed=True,future_grant=False,leases=[],ports=[],lease_policy='owner-waived-five-fds',external_scans=2)
record=dict(passed=True,decision='RETAIN_MIXED_OPERATOR_RESULT_FOR_SHARED_CORE_MODEL_GATE',cells=cells,actual_GPU_launch_verified=True,
 full_output_pairs=29,full_output_elements=176615424,changed_input_graph_replays=9,timing_samples=96,artifact_hashes_verified=37,
 independent_exact_saved_CPU_replay=True,raw_arrays_bytes=replay['raw_arrays_bytes'],raw_arrays_collected_locally=False,
 imported_images=p['loaded_images']['numerical'],numerical_objects_recompiled=False,host_qualifier_build='R729',
 all23_original_numerical_cases_and96_samples_retained=True,additional_full2048_graph_cases=6,
 complete_original_FP64_witnesses_retained=True,additional_full_chunk_graph_FP64_rows=[0,1024,2047],
 no_precision_or_arithmetic_change=True,sampled_whole_fixture_peaks_C=peaks,receipt=receipt,
 default_enabled=False,normal_model_caller_connected=False,selected_normal='R718',model_inference=False,model_performance_measured=False,
 quality_assessed=False,MTP_optimization_paused=True,no_fitted_context_cutoff=True,no_arbitrary_minimum_gain_floor=True,
 all_warmups_and_slow_samples_retained=True,cause_of_timing_delta_identified=False,
 next='Integrate only the exact qualified object behind explicit shared-core ordinary-prefill semantics, then one canonical original-Q2 PP2048/chunk2048/TG128 comparison through256K. Retain every loss and order. No default promotion from static packets/operator timing or fitted context cutoff.')
(H/'result.json').write_text(json.dumps(record,indent=2)+'\n')
report='''<!-- SPDX-License-Identifier: MIT -->
# R730: actual GPU test of complete-chunk attention specialization

The R728 private specialization has now run on the gfx1151 GPU. Numerical,
changed-input graph, complete loaded-image, independent full saved-array CPU
replay and retirement checks pass. Performance is mixed. Both256K masks improve
in both order strata;the128K retained-real mask regresses in both. Retain every
result for the shared-core original-model comparison. Normal R718 is unchanged;
there is no new model PP/TG, MTP or task-quality measurement.

| Context | Mask | Selected parent ms | Candidate ms | Latency change | AB | BA | Faster pairs |
|---:|---|---:|---:|---:|---:|---:|---:|
'''
for c in cells:
 report+=f"| {c['context']} | {c['mask']} | {c['native_ms']:.6f} | {c['candidate_ms']:.6f} | {c['latency_delta_percent']:+.6f}% | {c['order_delta_percent']['AB']:+.6f}% | {c['order_delta_percent']['BA']:+.6f}% | {c['improving_pairs']}/4 |\n"
report+='''
Negative latency change means faster. Each cell is one complete2048-row
attention operator including mask compaction,QK,softmax,PV and output. Four
predeclared warmups precede two ABBA blocks;all96 device-event/completed-wall
samples remain in [the CSV](ATTENTION-CHUNK2048-R730-SAMPLES.csv). No pooling
across contexts/masks,discarded slow sample or fitted context cutoff. Transfers,
CPU oracle,allocation and archive work are outside the operator event. The
retained real masks are historical R428 ordinal0 operands,not newly captured
R718 routing. These milliseconds cannot be relabeled as model token rates.

## What actually passed

All29 full output pairs contain176615424 values and match bit for bit,
including signed zero. The original23cases and96timings remain;only six extra
full2048 graph cases are added,three early and three late. Nine changed-input
replays bind actual functions,grids,blocks and all ten explicit arguments.
Small/partial/last-only calls use the exact selected fallback. Input immutability,
output guards,deterministic replay,final-group ownership and232malformed-view
refusals pass. All original FP64 witnesses remain;the six added full-chunk graph
cases check rows0/1024/2047. The independent Python oracle reproduces the C++
witnesses within1e-11 and both outputs pass the original1e-3abs/rel bound.
The exact-to-parent contract does not establish original-F32 equivalence or
model/task quality.

The actual R718/R720 tagged parent and exact compiled R728 candidate objects
are imported without numerical recompilation. R729 builds only the host/C17
qualifier and passes seven CTests,including normal/ASan/UBSan/LSan checks.
Both whole embedded images and all four device function bodies remain exact.
The actual loaded images are also captured and verified after GPU execution.
[R728 implementation/static evidence](ATTENTION-CHUNK2048-PREPARATION-R728.md).

The GPU command, frozen reviewer, driver, collection, external verifier and
post-release complete CPU replay exit0. All37artifact hashes verify;36metadata/
image files are collected locally. Full arrays remain hash-bound on .157 and
outside Git. CPU tests cover61extended-log defects,16loaded-envelope defects,
60scope/stage/failure controls,plus the unchanged47legacy/49tagged reader
controls and source/entry/composition CTests. None of those CPU tests substitutes
for this actual GPU test.

## Decision

The single axis remains compile-time query geometry2048/0. Arithmetic,stored
precision,mask/tag order,softmax/PV,sevenbarrier sites and ABI remain unchanged.
The static15-packet reduction is not identified as the cause of any timing
change. Most cells change with order,while256K improvements and128K real-mask
loss remain visible. No arbitrary gain floor or context cutoff is introduced.
A shared-core ordinary-prefill original-model comparison is still required
before default promotion;HTTP/MTP integration is not inferred. Latest complete
model curve remains [R720](ATTENTION-TAGGED-NORMAL-MODEL256K-R720.md),normalR718
selected,MTPoptimization paused,PP2300/ordinaryAR37 target still open.

## Closure

'''
report+=f"Plan `{receipt['plan_sha256']}`; strong `{receipt['strong_sha256']}`; release `{receipt['release_sha256']}` at `{receipt['released_at']}`.\n\n"
report+=f"Full raw archive {p['array_archive_uncompressed_bytes']}bytes;driver{driver['elapsed_s']:.3f}s;whole-fixture sampled CPU/GPU peaks{peaks['k10temp/temp1_input']:.3f}/{peaks['amdgpu/temp1_input']:.3f}C,CPU100C limit. Samples are not event-aligned.\n\n"
report+='''Two external scans verify owned PID/start/groups absent,KFD empty,unchanged
boot/model metadata and exact registry/receipt links. Owner-waived leases=[]
and ports=[];no lock reacquisition or port scan claimed. Scans precede saved
CPU replay;no later live scan asserted. No owned job/waiter/reservation/future
grant remains. No model inference,remote numerical build,install,tuning,model
payload/hash/conversion,foreign cleanup,deployment,merge or push occurred.
'''
(D/'ATTENTION-CHUNK2048-R730.md').write_text(report)
validation=R/'docs/development/validation/qwen-attention-chunk2048-component-r730-2026-11-05.json';validation.write_text(json.dumps(record,indent=2)+'\n')
(H/'publication-verification.json').write_text(json.dumps(dict(passed=True,result_sha256=sha(H/'result.json'),report_sha256=sha(D/'ATTENTION-CHUNK2048-R730.md'),validation_sha256=sha(validation),exact_Fraction_recomputation=True),indent=2)+'\n')
print(json.dumps(dict(passed=True,cells=cells,normal_changed=False,model_benchmark=False)))
