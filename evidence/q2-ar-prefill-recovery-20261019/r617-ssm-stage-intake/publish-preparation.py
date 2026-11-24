# SPDX-License-Identifier: MIT
"""Publish bounded diagnostic preparation,including rejected static instruments."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2]
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_bytes())
def put(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n')
a=read(H/'ISA-audit.json');b=read(H/'build-result.json');assert a['passed']and b['passed']
assert sha(R/a['object']['path'])==a['object']['sha256']and sha(R/a['image']['path'])==a['image']['sha256']
assert a['marks_per_wave']==4 and a['candidate_explicit_ABI_bytes']==168
assert read(H/'delivery-build-thermal/result.json')['exit_code']==0
assert read(H/'layout-thermal/result.json')['exit_code']==0
assert read(H/'guard-thermal/result.json')['exit_code']==0
assert '100% tests passed out of 7'in(H/'delivery-CTest.log').read_text()
assert '100% tests passed out of 2'in(H/'layout-CTest.log').read_text()
old=H.parent/'r616-ssm-q8-token-buffer';frozen=read(old/'window-plan.json')
for field in('source_sha256','analysis_source_sha256'):
 for n,w in frozen[field].items():assert sha(R/n)==w,n
correction=dict(initial_test_commit='1f515b1e8',initial_test_coverage_complete=True,initial_per_wave_mapping_wrong=True,canonical_wave_row='wave_id / WN',canonical_wave_tok='wave_id % WN',WN=2,corrected_test='tools/qualification/test-ssm-q8-token-buffer-layout.cpp',corrected_test_sha256=sha(R/'tools/qualification/test-ssm-q8-token-buffer-layout.cpp'),wrong_wave_assignments_rejected=57344,normal_and_sanitizer_CTests_pass=True,GPU_module_and_saved_review_unchanged=True,new_GPU_run=False)
paths=['tools/qualification/ssm-buffer-stages-compose.py','tools/qualification/ssm-buffer-stages-probe.h','tools/qualification/ssm-buffer-stages-probe.hip','tools/qualification/ssm-buffer-stages-entry.inc','tools/qualification/test-ssm-buffer-stages-binding.c','tools/qualification/test-ssm-buffer-stages-entry.cpp','tools/qualification/test-ssm-buffer-stages-compose.py','tools/qualification/test-kernel-stage-mark.cpp','tools/qualification/kernel-stage-mark.hpp','tools/qualification/ssm_buffer_stages/CMakeLists.txt','kernels/hip/qwen_flash/f16_projection_body.inc']
next_step='Link the immutable four-marker object to the original full-array/FP64/captured-graph/loaded-image harness and independent timer calibration;freeze a bounded GPU scope only after its CPU and live gates pass. Measure observation perturbation before interpreting issued-work intervals. The middle K64 probe is rejected statically;no pure-WMMA or reconstruction latency will be claimed.'
r=dict(schema='lie.qwen.ssm-buffer-stage-preparation.v1',passed=True,GPU_used=False,actual_GPU_test=False,canonical_body_unchanged=True,single_canonical_body=True,composition_reversible=True,source_sha256={n:sha(R/n)for n in paths},CPU_CTests=7,ASan_UBSan_LSan=True,valid_shapes_per_mode=1026,invalid_bindings_per_mode=8206,actual_enqueue_refusals_per_mode=35,sticky_launch_errors_per_mode=16,marker_coordinates_per_mode=184000,wrong_HIP_envelopes_rejected=4,composition_negative_controls=6,exact_native_functions=25,exact_native_metadata=True,native_ABI_bytes=160,private_instrument_ABI_bytes=168,private_instrument_arguments=13,marks_per_wave=4,resources=a['resources'],object=a['object'],image=a['image'],original_values_preserved_by_source=True,new_precision_narrowing=False,model_caller_integrated=False,normal_default_changed=False,selected='R584',MTP_paused=True,first_eight_marker_rejected=dict(kernarg_bytes=424,scratch_bytes=1116,VGPR_spill_count=406,GPU_run=False),bounded_eight_marker_rejected=dict(kernarg_bytes=172,scratch_bytes=1084,VGPR_spill_count=390,GPU_run=False),eight_marker_failure_preserved=True,initial_timer_reader_failure_preserved=True,timer_calibration_qualified=False,instrumentation_perturbation_measured=False,internal_intervals_measured=False,middle_stage_observation=False,resource_cause_qualified=False,performance_assessed=False,R616_CPU_correction=correction,goal_complete=False,future_grant=False,next=next_step)
put(H/'result.json',r);receipt=R/'docs/development/validation/qwen-ssm-buffer-stage-preparation-2026-10-30.json';put(receipt,r)
put(R/'third_party/gufo/qwen-ssm-buffer-stage-qualification.json',dict(schema='lie.qwen.ssm-buffer-stage.provenance.v1',license='MIT',upstream=dict(project='Gufo',pin='f783fedb9bea2ec7de941f6da4e02f4a4596b29e'),canonical_body='kernels/hip/qwen_flash/f16_projection_body.inc',reversible_private_instrumentation=True,numerical_object=a['object'],complete_module=a['image'],exact_native_functions=25,numerical_GPU_qualified=False,actual_GPU_launch_verified=False,performance_assessed=False,model_caller_integrated=False,normal_default_changed=False,source_preparation_receipt=str(receipt.relative_to(R))))
text='''<!-- SPDX-License-Identifier: MIT -->
# Selected-buffer SSM observation: source preparation R617

This delivery is CPU/static preparation only. No new GPU/model command,remote
build or device admission occurs. R584 stays selected,MTP stays paused. R616's
actual numerical pass/timing negative/strong release are unchanged.

## A failed instrument is not a diagnosis

The proposed eight-marker instrument sampled a middle K64 stage to separate
commit/barrier,lookahead issue and matrix work. Static qualification rejects
it:the initial version gains hidden grid arguments,a424byte kernarg segment,
1116bytes scratch and406spilled VGPR. Explicit bounded grid addressing and a
runtime sample index remove hidden arguments,but still leave1084bytes scratch
and390spills. Neither instrument is run on GPU;their source,metadata,objects'
SHAs and failed audit remain retained. No threshold was relaxed to admit them.

The first external-marker ISA reader also refused because it counted a
non-realtime s_sendmsg instruction alongside four s_sendmsg_rtn_b64 instructions.
The correction checks the exact realtime opcode and all four
MSG_RTN_GET_REALTIME operands. That reader failure is preserved separately.

The saved R191 known-work experiment already disproves reliable LDS-counter
persistence after a host gap. Definitions in the installed counter catalog do
not qualify them. Reusing those counts without a new control would manufacture
an apparent zero-stall result. No counter or hardware-bandwidth claim follows.

## Bounded four-marker instrument

A reversible three-edit build projection adds four external markers to the
single canonical numerical body without removing any native guard or adding
another numerical source owner. The canonical body bytes are unchanged.
Selected original-Q8 buffer-mode2,original values,F16 reconstruction,ordered
WMMA/F32 math,convolution/history/tails and both CTA barriers remain.

| Mark | Source boundary | Interpretation limit |
|---:|---|---|
| 0 | Before first lookahead | Setup before this point is excluded |
| 1 | After first lookahead | Issue boundary,not proof of memory completion |
| 2 | After full K loop and its final CTA barrier | Includes cooperative decode,LDS,lookahead,WMMA and waits |
| 3 | After convolution/transpose/store issue | Excludes global-store retirement |

Intervals from concurrent waves cannot be summed into operator time. This
instrument cannot isolate pure WMMA latency from reconstruction or identify a
resource cause. It will require independent event/clock calibration and a
predeclared complete-operator perturbation gate before any interpretation.

The final27-function module retains all25 selected native functions/full
metadata byte for byte. The private entry appends one explicit stamp pointer:
13arguments/168bytes,no hidden grid arguments. It derives bounded grid extent
from the already validated row count. Used VGPR211to212,reserved248unchanged,
LDS49,152unchanged,zero scratch;3868to3968static packets. Four realtime reads,
64WMMA and two CTA barrier sites verify over full ELF extents. These are static
facts,not timer accuracy,observed occupancy,numerical GPU or speed evidence.

Seven focused CPU tests pass,normally and under ASan/UBSan/leak checks.
Per mode:1026valid shapes,8206binding refusals,35actual pre-enqueue refusals,
16sticky launch failures and184000owned marker coordinates. The existing
implicit-grid and row-only marker modes retain their CPU index contract;the new
explicit-grid path ignores a deliberately wrong built-in extent. Four wrong
HIP envelopes and six wrong/duplicate composition anchors are rejected.

## R616 CPU wave-identity correction

The R616 output-coordinate test covered all65536tile outputs but assigned
wave identities using a permuted wave-row/token mapping. Correct coordinates
use wave_row=wave_id/WN and wave_tok=wave_id%WN withWN=2. The added independent
inverse owner check rejects57344permuted assignments that coverage alone misses.
Both corrected normal/sanitizer tests pass. Actual R616 device code,22bit-exact
GPU array pairs,44FP64 witnesses,loaded image,full replay and timing negative
are unchanged. The original weaker test/result are preserved in commit1f515b1e8;
they are not relabeled as having checked this inverse owner condition.

Remaining:link the immutable four-marker object to the original complete
numerical/graph/loaded-image harness;qualify calibration and perturbation on
GPU before using its intervals. No GPU scope is frozen or admitted by R617.
Broader P01/P05/E/F and2300PP/37AR remain open.
'''
(D/'SSM-BUFFER-STAGE-PREPARATION-R617.md').write_text(text)
# Append a correction;do not rewrite frozen R616 arrays or performance records.
f=D/'SSM-Q8-TOKEN-BUFFER-COMPONENT-R616.md';f.write_text(f.read_text()+'''\nR617 follow-up:the CPU wave-identity test is corrected to the canonical WN2
row/token mapping and gains an inverse-owner negative that catches57344wrong
assignments despite complete tile coverage. The original R616 GPU arrays,
loaded module,review and timings are unchanged. See [the correction and
observation preparation](SSM-BUFFER-STAGE-PREPARATION-R617.md).
''')
f=R/'README.md';s=f.read_text();at=s.index('The [actual current-buffer token-reuse comparison R616]');s=s[:at]+'''The [selected-buffer SSM observation preparation R617](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-BUFFER-STAGE-PREPARATION-R617.md)
adds a reversible four-marker diagnostic and corrects a CPU-only R616 wave-
identity test. Seven CPU/sanitizer tests/four wrong-HIP envelopes pass;all25
native functions stay exact and the accepted diagnostic has zero scratch.
Two intrusive eight-marker instruments are retained as static refusals,not
GPU results. Calibration,complete arrays and measurement perturbation remain
open;no new performance/default claim,R584selected,MTPpaused.

'''+s[at:];f.write_text(s)
f=R/'docs/PROGRESS.md';f.write_text('''## 2026-10-30 — R617 stage-observation source block;GPU gates open

R616's CPU coordinate test is corrected from a complete-but-permuted wave
mapping to actual WN2 ownership. The new inverse checker catches57344wrong
assignments;both normal/sanitizer tests pass. Frozen R616 GPU source/artifacts,
22bit-exact arrays/44FP64/timing negative and release remain unchanged.

An eight-marker current-buffer diagnostic fails static qualification:406then
390VGPR spills despite a bounded-grid refinement. Neither version is run on
GPU;the failures and exact source/metadata/images remain retained. A four-
external-marker version reuses the single canonical numerical body and retains
all25native instructions/metadata exactly,zero scratch and48KiBLDS. It adds an
explicit168byte diagnostic ABI and four verified realtime instructions. Seven
CPU/sanitizer tests,four wrong-HIP envelopes and six composition negatives pass.
The initial realtime opcode-reader mistake is retained and corrected.

This is source preparation,not a GPU result or a kernel speedup. Next link the
immutable object to full-array/FP64/graph/loaded-image qualification and separate
clock calibration/complete-operator perturbation gates. It cannot isolate pure
WMMA from reconstruction. R584selected,MTPpaused,P01/P05/E/F/targets open;no
remote scope or futuregrant. Local masked CPUpeak89.125C below98C.
[Record](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-BUFFER-STAGE-PREPARATION-R617.md).

'''+f.read_text())
f=R/'docs/development/REFACTORING-ROADMAP-2026-10-14.md';f.write_text(f.read_text()+'''
### 2026-10-30 — R617 selected SSM observation preparation

- [x] Correct R616's CPU wave-identity permutation;inverse owner catches57344
  bad assignments. Both sanitizer/normal tests pass;actual GPU result unchanged.
- [x] Retain R191's failed LDS-counter persistence control;do not treat catalog
  entries or zero denominators as evidence of a current resource cause.
- [x] Build middle-stage instrument;strict audit refuses406then390VGPR spills.
  Preserve both failures,no GPU run or relaxed gate.
- [x] Build reversible four-external-marker instrument;25native functions/meta
  exact,168byte explicit ABI,zero scratch,4realtime reads,48KiBLDS.
- [x] Seven CPU/sanitizer tests,four wrong-HIP envelopes,six composition negatives.
- [ ] Link exact numerical object to full-array/FP64/graph/loaded-image harness.
- [ ] Freeze a fresh bounded scope;qualify device clock and complete-operator
  observation cost. Keep overlapping intervals distinct from resource causes.
- [ ] Use qualified current measurements to choose the next source axis;pure
  WMMA/reconstruction separation remains unresolved.

[Preparation](../benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/SSM-BUFFER-STAGE-PREPARATION-R617.md).
P01/P05/E/F and2300PP/37AR stay open;R584selected,MTPpaused.
''')
f=D/'LATEST-EXPERIMENT-TESTS.md';s=f.read_text();at=s.index('\n',s.index('| R616 selected-buffer256-token reuse |'))+1;s=s[:at]+'| R617 selected-buffer stage observation | No GPU run | No timing/performance claim | Seven CPU/sanitizer tests pass;two intrusive instruments refused;four-marker calibration/numerical GPU gates open |\n'+s[at:];f.write_text(s)
c=read(H.parent/'CURRENT.json');c['r617']=dict(receipt=str(receipt.relative_to(R)),GPU_used=False,actual_GPU_test=False,CPU_CTests=7,native_functions_exact=25,accepted_diagnostic_scratch_bytes=0,eight_marker_attempts_refused=True,R616_CPU_inverse_owner_correction=True,numerical_GPU_qualified=False,timer_calibration_qualified=False,normal_default_changed=False)
c['previous_goal_turn_classification']='progress:R616 actual source/GPU numerical/timing qualification committed1f515b1e8'
c['current_goal_turn_classification']='progress:R616 CPU ownership correction;current-buffer observation source built and tested;intrusive instruments rejected,qualified static four-marker object retained'
c['latest_completed_block']='R617 CPU/static SSM observation preparation;actual GPU calibration/arrays/perturbation remain open'
for key in('next','next_action','next_available_safe_action','current_work'):c[key]=next_step
c['goal_complete']=c['goal_achieved']=False;put(H.parent/'CURRENT.json',c)
print(json.dumps(dict(passed=True,GPU_used=False,CPU_CTests=7,corrected_R616_CTests=2,numerical_GPU_gates_open=True)))
