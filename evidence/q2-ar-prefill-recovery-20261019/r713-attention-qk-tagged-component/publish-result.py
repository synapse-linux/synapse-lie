# SPDX-License-Identifier: MIT
"""Publish the full matched attention matrix, with no cross-workload pooling."""
import csv,hashlib,json
from fractions import Fraction
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;P=E/'r712-attention-qk-tagged-preparation'
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
p=read(H/'window-plan.json');root=H/p['label'];v=read(H/'verification.json');replay=read(H/'remote-full-array-replay.json')
q=read(root/'independent-review.json')['case_results']['numerical'];a=read(P/'static-audit.json');machine=read(P/'machine-branch-proof.json')
assert v['passed']and v['artifact_hashes_verified']==36 and v['external_passed']and replay['passed']
assert replay['identical_to_frozen_review']and replay['artifact_hashes_reverified_after_replay']
assert read(H/'actual-window-driver-result.json')['actual_child_exit_code']==0
assert q['full_output_elements']==101117952 and a['passed']and machine['passed']
assert len(a['native_functions_exact'])==7 and machine['negative_machine_controls']==48
rows=q['log']['timings'];assert len(rows)==96
specs={s['index']:s for s in q['arrays']['records']};cells=[]
for index in sorted({x['index']for x in rows}):
    events=[x for x in rows if x['index']==index];s=specs[index];assert len(events)==12
    f=lambda x:Fraction(str(x))
    measured=events[4:];native=sum(f(x['hip_ms'])for x in measured if x['arm']==4)/4
    cand=sum(f(x['hip_ms'])for x in measured if x['arm']==1)/4
    pairs=[]
    for j in (4,6,8,10):
        pair=events[j:j+2];n=next(x for x in pair if x['arm']==4);c=next(x for x in pair if x['arm']==1)
        pairs.append(dict(first=pair[0]['arm'],delta_percent=float((f(c['hip_ms'])/f(n['hip_ms'])-1)*100)))
    strata={}
    for name,nn,cc in [('AB',[4,8],[5,9]),('BA',[7,11],[6,10])]:
        strata[name]=float((sum(f(events[i]['hip_ms'])for i in cc)/sum(f(events[i]['hip_ms'])for i in nn)-1)*100)
    cell=dict(index=index,context=s['start']+s['rows'],mask='retained-actual-ordinal0'if index%2 else'identical',
        native_ms=float(native),candidate_ms=float(cand),latency_delta_percent=float((cand/native-1)*100),
        order_delta_percent=strata,pairs=pairs,improving_pairs=sum(x['delta_percent']<0 for x in pairs))
    cells.append(cell)
assert len(cells)==8
external=read(H/'external-check.json');assert external['passed']and len(external['scans'])==2
obs=read(root/'case-0-numerical.observations.json')
peaks={k:max(x['sensors'].get(k,0)for x in obs)/1000 for k in ('k10temp/temp1_input','amdgpu/temp1_input')}
release=read(root/'release.json')
receipt=dict(label=p['label'],plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
 released_at=release['released_at'],passed=True,future_grant=False,leases=[],ports=[],lease_policy='owner-waived-five-fds',external_scans=2)
record=dict(passed=True,decision='RETAIN_OPERATOR_POSITIVE_WITH_DENSE256K_COUNTEREVIDENCE_FOR_MODEL_GATE',cells=cells,
 actual_GPU_launch_verified=True,complete_array_records=23,full_output_elements=101117952,changed_input_graph_replays=3,
 exact_saved_CPU_replay=True,artifact_hashes_verified=36,raw_arrays_bytes=replay['raw_arrays_bytes'],
 native_image=read(H/'build-result.json')['expected_images']['parent'],candidate_image=read(H/'build-result.json')['expected_images']['candidate'],
 numerical_objects_recompiled=False,source_sha256=read(H/'build-result.json')['source_sha256'],
 CPU_reader_controls_per_exact_mode=49,CPU_loaded_image_controls=16,CPU_method_controls=len(read(H/'method-checks.json')['negative_controls']),
 CPU_fresh_state_controls=len(read(H/'freeze-checks.json')['invalid_fresh_states_rejected']),
 sampled_whole_fixture_peaks_C=peaks,receipt=receipt,default_enabled=False,model_caller_connected=False,
 selected_normal='R654',MTP_optimization_paused=True,model_inference=False,model_performance_measured=False,
 quality_assessed=False,no_arbitrary_minimum_gain_threshold=True,all_warmups_and_slow_samples_retained=True,
 cause_of_timing_delta_identified=False,
 next='Retain the compact-tag candidate for shared-core original-model qualification,including the dense256K loss and every order/sample. No automatic context cutoff,no minimum-gain floor and no default promotion before the model gate.')
(H/'result.json').write_text(json.dumps(record,indent=2)+'\n')
with(D/'ATTENTION-QK-TAGGED-R713-SAMPLES.csv').open('w',newline='')as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
report='''<!-- SPDX-License-Identifier: MIT -->
# R713: actual masked-QK attention GPU comparison

The private R712 compact-mask query-tag candidate passes full exact numerical/
FP64,graph/image,saved CPU replay and retirement gates. Complete operator means
improve on all four saved-actual masks and three identical-mask depths; the
identical256K case regresses. Retain the small positives for the shared-core
model gate with that counterevidence. Normal R654 remains unchanged; there is
no new original-model PP/TG or task-quality result.

| Depth | Mask | Native ms | Candidate ms | Latency change | AB | BA | Faster pairs |
|---:|---|---:|---:|---:|---:|---:|---:|
'''
for c in cells:
    report+=f"| {c['context']} | {c['mask']} | {c['native_ms']:.6f} | {c['candidate_ms']:.6f} | {c['latency_delta_percent']:+.6f}% | {c['order_delta_percent']['AB']:+.6f}% | {c['order_delta_percent']['BA']:+.6f}% | {c['improving_pairs']}/4 |\n"
report+='''
All96 event/wall samples, including32 predeclared warmups, remain in the
[sample CSV](ATTENTION-QK-TAGGED-R713-SAMPLES.csv). Each cell uses one full
2048-row attention call/event, four warmups then two ABBA blocks. These are
complete compaction/K/V/QK/softmax/PV/output times, not isolated WMMA timings.
No average pools different masks or depths; transfers, CPU oracle and archive
work are outside the event. Saved real masks are the hash-bound R428 ordinal0
inputs also used by R639; this is historical fixed-operand replay, not a new
current-model routing histogram or throughput measurement.

## Actual numerical and launch qualification

All23 complete array records contain101117952 output elements. Parent and
candidate compare bit for bit, including sign/zero bits; input immutability,
guards, deterministic replay, last-group ownership and184 invalid descriptor
refusals pass. Three changed-input graph replays bind both actual functions,
grids,256-thread blocks and all ten real arguments. FP64 checks cover every
nontimed row and first/middle/last rows of timed cases; the independent Python
formula reproduces each saved C++ FP64 witness within1e-11. This is the retained
WMMA contract, not original-F32 fidelity or general model/task quality.

The exact R712 candidate and selected R654 parent objects are linked without
numerical recompilation. Complete loaded images match their frozen expected
bytes. Shared source keeps four-query K/V reuse, order, mask/tail rules,
softmax/PV and all seven block-barrier sites. Only eight QK WMMA and16 K-fragment
LDS-read sites are conditionally bypassed; the six PV sites remain outside the
branch. [Implementation/CPU/static scope](ATTENTION-QK-TAGGED-PREPARATION-R712.md).

Fixture, frozen reviewer, driver, collector and exact saved CPU replay exit0.
All36 artifact hashes verify;35 metadata/image files are collected locally.
The1086929404-byte uncompressed full-array archive remains retained remotely,
hash-bound and outside Git. The reader rejects49 defects per normal/host-
sanitized exact mode, including one-ULP and signed-zero errors that the old
tolerance would accept. The legacy one-query47-control test also passes. The loaded-image reader rejects16 synthetic envelope defects;
retained lifecycle helpers pass60 method/failure/stage and20 fresh-state controls.

## Decision and evidence limits

This implementation derives visibility once per source word during existing
compact-list emission. Its four flags use unused high bits of the original
block IDs; no extra LDS or per-key-tile global mask producer is added. Every
original ID/order and K/V/softmax/PV operation is retained. Wide bitmap masks
run native QK unconditionally. The changed integer work/schedule and QK pruning
are the admitted single algorithmic hypothesis; no dynamic counter ledger
isolates their individual contributions to the observed timing differences.
The kernel's lower VGPR count does not establish an occupancy or speed cause.

All eight means,order strata and slow samples remain. The identical256K loss
is not hidden by pooling workloads,rerunning unchanged trials,discarding small
positives or fitting a context cutoff. R711's per-key-tile-probe regression
remains preserved as a distinct implementation result. The new candidate is
retained for shared-core model qualification with the wide-mask counterevidence.
No default switch or model acceleration is claimed. Latest original-model
corpus-walk remains R702 through256K; PP2300/ordinary-AR37 remain open and MTP
optimization stays paused.

## Closure

'''
report+=f"Plan `{receipt['plan_sha256']}`; strong `{receipt['strong_sha256']}`; release `{receipt['release_sha256']}` at `{receipt['released_at']}`.\n\n"
report+=f"Sampled whole-fixture CPU/GPU peaks {peaks['k10temp/temp1_input']:.3f}/{peaks['amdgpu/temp1_input']:.3f} C, CPU limit100 C; samples are not event-aligned. Driver{read(H/'actual-window-driver-result.json')['elapsed_s']:.3f}s.\n\n"
report+='''Two external scans verify owned PID/start/groups absent,KFD empty, unchanged
boot/model metadata and exact registry/receipt links. Owner-waived leases=[]
and ports=[]; no five-lock/port action is claimed. Scans precede saved CPU
replay; no later live scan is asserted. No owned job/waiter/reservation/future
grant remains, and no model inference/remote build/install/tuning/conversion/
model hash/foreign cleanup occurred.
'''
(D/'ATTENTION-QK-TAGGED-R713.md').write_text(report)
validation=R/'docs/development/validation/qwen-attention-qk-tagged-component-r713-2026-11-01.json'
validation.write_text(json.dumps(record,indent=2)+'\n')
(H/'publication-verification.json').write_text(json.dumps(dict(passed=True,result_sha256=sha(H/'result.json'),validation_sha256=sha(validation),report_sha256=sha(D/'ATTENTION-QK-TAGGED-R713.md'),exact_Fraction_recomputation=True),indent=2)+'\n')
current=E/'CURRENT.json';(H/'CURRENT-before.json').write_bytes(current.read_bytes());c=read(current)
c['latest_release']=receipt;c['active_gpu_window']=None;c['active_window']=None
c['latest_actual_operator_result']=record
c['next_work']='Qualify the R713 compact-tag attention positive through the shared-core model path;retain dense256K and all prior counterevidence. NormalR654 remains selected,MTPpaused.'
c.update(latest_completed_block='R712/R713 compact-list QK query tags implemented and GPU-qualified. Actual-mask operator positives at8K/32K/128K/256K retained with identical256K counterevidence;shared-core model gate next,normalR654 unchanged.',latest_remote_window=receipt,latest_actual_release=receipt,latest_operator_qualification={'label': 'R713', 'report': 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-QK-TAGGED-R713.md', 'passed': True, 'model_PP_TG_measured': False, 'decision': 'RETAIN_OPERATOR_POSITIVE_WITH_DENSE256K_COUNTEREVIDENCE_FOR_MODEL_GATE'},latest_attention_qk_tagged_component=record,active_CPU_completion_worker=None,owned_gpu_work_remaining=False,optimization_status='active_goal;normalR654selected;R713operatorpositive_retained_for_model_gate;MTPpaused',next=record['next'])
for key in ['next_action','next_available_safe_action']:c[key]=record['next']
c['latest_actual_operator_result']={'label': 'R713', 'passed': True, 'result': 'evidence/q2-ar-prefill-recovery-20261019/r713-attention-qk-tagged-component/result.json', 'result_sha256': 'f8a3f010f9b792c0a8460e66fef7f74d47f94c8e856441758a473b2db4579def', 'report': 'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/ATTENTION-QK-TAGGED-R713.md', 'decision': 'RETAIN_OPERATOR_POSITIVE_WITH_DENSE256K_COUNTEREVIDENCE_FOR_MODEL_GATE', 'model_performance_measured': False}
c['latest_attention_qk_tagged_component']=c['latest_actual_operator_result']
c['latest_attention_qk_tagged_preparation']={'label': 'R712', 'passed': True, 'CPU_only': True, 'validation': 'docs/development/validation/qwen-attention-qk-tagged-preparation-r712-2026-11-01.json', 'sha256': '3cf18eaa325618606685b9746becdb2ff9670cdc50e0dedf736f1ee59200fe60'}
c.pop('next_work',None)
current.write_text(json.dumps(c,indent=2)+'\n')
provenance=dict(schema='lie.numerical-port-provenance.v1',license='MIT',SPDX_License_Identifier='MIT',source_pin='f783fedb9bea2ec7de941f6da4e02f4a4596b29e',parent_provenance='third_party/gufo/qwen-attention-port.json',
 upstream_reference='independently fetched Gufo f783fedb;existing attention provenance retained',
 numerical_owner='kernels/hip/qwen_flash/attention_wmma.hpp',source_sha256=a['source_sha256'],
 candidate='tools/qualification/attention-qk-tagged.hip:WmmaQkTaggedAttentionKernel',
 integer_adapter='kernels/hip/qwen_flash/attention_qk_compact_tag.h',
 caller='lie_diag_attention_qk_tagged_submit;shared C17 view-plan;no model caller yet',
 target='gfx1151/wave32',shape=dict(query_heads=24,KV_heads=2,dim=256,queries_per_CTA=4,keys_per_tile=16),
 source_arithmetic_and_precision_retained=True,model_caller_connected=False,default_enabled=False,
 actual_candidate_GPU_launch_verified=True,GPU_numerically_qualified=True,operator_performance_measured=True,
 model_performance_measured=False,preparation='docs/development/validation/qwen-attention-qk-tagged-preparation-r712-2026-11-01.json',
 GPU_qualification=str(validation.relative_to(R)),decision=record['decision'])
(R/'third_party/gufo/qwen-attention-qk-tagged.json').write_text(json.dumps(provenance,indent=2)+'\n')
print(json.dumps(dict(passed=True,cells=cells,normal_changed=False,model_benchmark=False)))
