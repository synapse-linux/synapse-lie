# SPDX-License-Identifier: MIT
"""Publish the full matched attention matrix, with no cross-workload pooling."""
import csv,hashlib,json
from fractions import Fraction
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent;P=E/'r710-attention-qk-prune-preparation'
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
    assert cell['latency_delta_percent']>0 and all(x>0 for x in strata.values())
    cells.append(cell)
assert len(cells)==8
external=read(H/'external-check.json');assert external['passed']and len(external['scans'])==2
obs=read(root/'case-0-numerical.observations.json')
peaks={k:max(x['sensors'].get(k,0)for x in obs)/1000 for k in ('k10temp/temp1_input','amdgpu/temp1_input')}
release=read(root/'release.json')
receipt=dict(label=p['label'],plan_sha256=sha(H/'window-plan.json'),strong_sha256=v['strong_sha256'],release_sha256=v['release_sha256'],
 released_at=release['released_at'],passed=True,future_grant=False,leases=[],ports=[],lease_policy='owner-waived-five-fds',external_scans=2)
record=dict(passed=True,decision='EXACT_NUMERICS_COMPLETE_OPERATOR_REGRESSION_ALL_EIGHT_CELLS',cells=cells,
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
 next='Retain this predicate-per-tile implementation OFF. Evaluate reuse of query-visibility bits during existing compact-mask production,without repeating per-tile mask probes. Separate preparation and actual GPU qualification;do not retry this unchanged instance or fit context cutoffs.')
(H/'result.json').write_text(json.dumps(record,indent=2)+'\n')
with(D/'ATTENTION-QK-PRUNE-R711-SAMPLES.csv').open('w',newline='')as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
report='''<!-- SPDX-License-Identifier: MIT -->
# R711: actual masked-QK attention GPU comparison

The private R710 shared-body candidate passes full exact numerical/FP64,
graph/image, saved CPU replay and retirement gates. Its complete operator is
slower in all eight workload cells and both order strata. Keep this concrete
predicate-per-tile instance OFF. Normal R654 is unchanged; there is no new
original-model PP/TG or task-quality result.

| Depth | Mask | Native ms | Candidate ms | Latency change | AB | BA | Faster pairs |
|---:|---|---:|---:|---:|---:|---:|---:|
'''
for c in cells:
    report+=f"| {c['context']} | {c['mask']} | {c['native_ms']:.6f} | {c['candidate_ms']:.6f} | {c['latency_delta_percent']:+.6f}% | {c['order_delta_percent']['AB']:+.6f}% | {c['order_delta_percent']['BA']:+.6f}% | {c['improving_pairs']}/4 |\n"
report+='''
All96 event/wall samples, including32 predeclared warmups, remain in the
[sample CSV](ATTENTION-QK-PRUNE-R711-SAMPLES.csv). Each cell uses one full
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

The exact R710 candidate and selected R654 parent objects are linked without
numerical recompilation. Complete loaded images match their frozen expected
bytes. Shared source keeps four-query K/V reuse, order, mask/tail rules,
softmax/PV and all seven block-barrier sites. Only eight QK WMMA and16 K-fragment
LDS-read sites are conditionally bypassed; the six PV sites remain outside the
branch. [Implementation/CPU/static scope](ATTENTION-QK-PRUNE-PREPARATION-R710.md).

Fixture, frozen reviewer, driver, collector and exact saved CPU replay exit0.
All36 artifact hashes verify;35 metadata/image files are collected locally.
The1086929404-byte uncompressed full-array archive remains retained remotely,
hash-bound and outside Git. The reader rejects49 defects per normal/host-
sanitized exact mode, including one-ULP and signed-zero errors that the old
tolerance would accept. Legacy one-query47-control and wave49-control tests
also pass. The loaded-image reader rejects16 synthetic envelope defects;
retained lifecycle helpers pass60 method/failure/stage and20 fresh-state controls.

## Decision and evidence limits

The predicate, branch, added16B LDS and altered machine schedule can oppose
the eliminated QK work. Different mask cases show different regressions, but
no dynamic stage-cost/counter ledger identifies their individual causes.
Zero scratch and slightly fewer VGPRs are not performance proof. Source WMMA
invocation savings are not converted into predicted milliseconds or bandwidth.
No minimum-gain floor is applied and no context selector is fitted. R432's
QK-pruning algorithm is not permanently vetoed by this implementation result.

The next distinct proposal is to reuse visibility metadata already available
while compacting the mask, avoiding these per-tile probes. It is not implemented,
tested or admitted by this record. No unchanged model retry follows this negative
operator result. Latest original-model corpus-walk remains R702 through256K;
PP2300/ordinary-AR37 remain open and MTP optimization stays paused.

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
(D/'ATTENTION-QK-PRUNE-R711.md').write_text(report)
validation=R/'docs/development/validation/qwen-attention-qk-prune-component-r711-2026-11-01.json'
validation.write_text(json.dumps(record,indent=2)+'\n')
intake=read(E/'r702-ssm-group8-model256k/intake.json');assert intake['passed']and intake['all_trace_rows_accounted']and intake['unclassified_ns']==0
late=next(x for x in intake['kernels']if x['arm']=='OFF'and x['phase']=='prefill'and 'WmmaCausalAttentionKernel<4u, 16u, true, true, 2048u>'in x['name'])
assert late['calls']==1152 and late['calls_per_unit']==9 and abs(late['ms_per_unit']-166.5894990078125)<1e-12
prep=dict(passed=True,CPU_only=True,GPU_used=False,CTests=6,native_functions_byte_metadata_exact=7,
 independent_key_visibility_checks_per_mode=a['CPU_records'][0]['independent_key_checks'],
 actual_entry_refusals_per_mode=27,actual_entry_recorded_launches_per_mode=120,negative_machine_controls=48,
 source_sha256=a['source_sha256'],static_audit_sha256=sha(P/'static-audit.json'),machine_proof_sha256=sha(P/'machine-branch-proof.json'),
 current_cost_intake_sha256=sha(E/'r702-ssm-group8-model256k/intake.json'),current_late_prefill_ms_per_chunk=late['ms_per_unit'],
 first_compile_scratch_bytes=24,qualified_compile_scratch_bytes=0,new_precision=False,new_quantization=False,
 implementation_complete=True,model_caller_connected=False,model_PP_TG_measured=False,default_enabled=False,
 later_GPU_followup=str(validation.relative_to(R)),future_grant=False)
vp=R/'docs/development/validation/qwen-attention-qk-prune-preparation-r710-2026-11-01.json';vp.write_text(json.dumps(prep,indent=2)+'\n')
preport='''<!-- SPDX-License-Identifier: MIT -->
# R710: private wholly-masked-QK tile pruning

This block implements, compiles and CPU/static-tests a distinct part of R432's
reuse-preserving proposal. Its later [actual GPU test R711](ATTENTION-QK-PRUNE-R711.md)
passes exact numerics but regresses in every cell. The preparation itself has
no GPU timing or model PP/TG; normal R654 remains selected.

The retained R702 original-model profile prices the late sparse attention
instance at166.589499ms/chunk2048,9 calls/chunk on its full-prefix average.
R432's historical48 masks have2.597-6.846% wholly masked row tiles; those
counts are not a current histogram, dynamic instruction count or speed estimate.
R637 was already completed by R638/R639/R641; that staging hypothesis was not
missing and is not retried. QK-only work removal is a different axis.

Four integer producers test each query against the current four gathered
selection blocks, respecting original order, ratio4, causal visibility,
incomplete tails and nonlive queries. Their four flags occupy16 new LDS bytes
and use the existing post-K block barrier. A row tile covers queries(0,1),
(1,2) or(2,3); only when both flags are zero is its eight-WMMA QK chain bypassed.
Scores are still explicitly zero-published, rather than left uninitialized.
K/V loads/reuse, tile order, softmax, PV including multiplication by zero,
all seven barriers and existing numerical formats remain their one shared
source. This is not new weight/activation compression or a new softmax.

The first count-bounded helper forced its addressable Tile to24 bytes of
private memory/thread, with actual scratch loads/stores despite zero reported
VGPR spills. That object was not run. A fixed four-iteration unroll retains
the same integer result and removes private memory. Initial source/ISA/failure
and corrected compile/tests remain separate.

| Static property | Native early | Candidate early | Native late | Candidate late |
|---|---:|---:|---:|---:|
| Used VGPR | 231 | 226 | 223 | 222 |
| SGPR | 41 | 45 | 41 | 45 |
| LDS bytes | 29744 | 29760 | 29744 | 29760 |
| Scratch/spills | 0 | 0 | 0 | 0 |
| Block-barrier sites | 7 | 7 | 7 | 7 |
| Static WMMA sites | 14 | 14 | 14 | 14 |

All seven native functions and full metadata are byte-exact against the
selected R654 archive/module; the qualifier imports that retained parent,
not the rebuilt sibling. The private module has two actual early/late
instances,256 threads,wave32 and the original328-byte kernarg surface.
Full-function disassembly binds the real conditional branch around exactly
eight QK WMMA and16 K-fragment LDS128 reads, before score stores. All six PV
WMMA sites and all barriers remain outside that conditional region. Forty-eight
mutated machine controls are rejected; no dynamic frequency/occupancy/speed
claim follows from these static checks.

Six CTests pass: visibility oracle, shared C17 span/geometry plan and exact
borrowed-entry recorder, each normal and ASan/UBSan/LeakSanitizer. Visibility
is independently enumerated over physical keys, partial query groups, sparse/
future/padding bits, empty work and depths through256K. Each entry mode records
120 actual calls over early/late/partial/last-only forms, rejects27 malformed
loans before enqueue, preserves stream/ten arguments and injected enqueue errors.
The underlying C17 owner supplies more than76million geometry/ownership checks
per mode. GPU remains masked during preparation, CPU limit98 C.

The implementation stays diagnostic and is not a model/server default. R711
separately records the full GPU arrays, graphs/images, operator timings,
independent saved replay and release. No model benchmark or quality claim is
substituted by these CPU and ISA tests; MTP optimization remains paused.
'''
(D/'ATTENTION-QK-PRUNE-PREPARATION-R710.md').write_text(preport)
(P/'publication-verification.json').write_text(json.dumps(dict(passed=True,static_audit_sha256=sha(P/'static-audit.json'),validation_sha256=sha(vp),report_sha256=sha(D/'ATTENTION-QK-PRUNE-PREPARATION-R710.md'),CPU_only=True),indent=2)+'\n')
(H/'publication-verification.json').write_text(json.dumps(dict(passed=True,result_sha256=sha(H/'result.json'),validation_sha256=sha(validation),report_sha256=sha(D/'ATTENTION-QK-PRUNE-R711.md'),exact_Fraction_recomputation=True),indent=2)+'\n')
current=E/'CURRENT.json';(H/'CURRENT-before.json').write_bytes(current.read_bytes());c=read(current)
c.update(latest_completed_block='R710/R711 private QK tile pruning implemented,CPU/ISA/GPU exact arrays/replay/36hashes/retirement pass;all8operator cells regress,privateOFF,normalR654retained.',
 latest_release=receipt,latest_remote_window=receipt,active_gpu_window=None,active_window=None,active_CPU_completion_worker=None,
 optimization_status='active_goal;normalR654selected;latestGPUoperatorR711closed;MTPpaused',next=record['next'])
for k in ('next_action','next_available_safe_action'):c[k]=c['next']
c['latest_attention_qk_prune_preparation']=prep;c['latest_attention_qk_prune_component']=record
current.write_text(json.dumps(c,indent=2)+'\n')
provenance=dict(SPDX_License_Identifier='MIT',source_pin='f783fedb9bea2ec7de941f6da4e02f4a4596b29e',
 parent_provenance='third_party/gufo/qwen-attention-port.json',numerical_owner='kernels/hip/qwen_flash/attention_wmma.hpp',
 source_sha256=a['source_sha256'],candidate='tools/qualification/attention-qk-prune.hip:WmmaQkPrunedAttentionKernel',
 integer_adapter='kernels/hip/qwen_flash/attention_qk_tile_visibility.h',
 caller='lie_diag_attention_qk_prune_submit;shared C17 view-plan admission;no model caller',
 target='gfx1151/wave32',shape=dict(query_heads=24,KV_heads=2,dim=256,queries_per_CTA=4,keys_per_tile=16),
 source_arithmetic_and_precision_retained=True,model_caller_connected=False,default_enabled=False,
 actual_candidate_GPU_launch_verified=True,GPU_numerically_qualified=True,operator_performance_measured=True,
 model_performance_measured=False,preparation=str(vp.relative_to(R)),GPU_qualification=str(validation.relative_to(R)),
 decision=record['decision'])
(R/'third_party/gufo/qwen-attention-qk-prune.json').write_text(json.dumps(provenance,indent=2)+'\n')
print(json.dumps(dict(passed=True,cells=cells,normal_changed=False,model_benchmark=False)))
