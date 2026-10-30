# SPDX-License-Identifier: MIT
"""Publish only completed CPU/static gates and the separately observed live run."""
import datetime
import hashlib
import json
from pathlib import Path

R=Path(__file__).resolve().parents[3]
H=Path(__file__).resolve().parent
E=H.parent
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
b=read(H/'build-result.json');a=read(H/'ISA-audit.json');v=read(H/'self-check.json')
assert b['passed'] and a['passed'] and v['passed']
assert not a['numerical_GPU_qualified'] and not a['performance_assessed']
state=read(E/'CURRENT.json')
assert state['selected'].startswith('R584 ') and state['active_runtime']['driver_session_id']=='48992'
assert state['latest_release']['label']=='lie-ssm-lds-colour-model8k-20261030-r622'
observation=max((E/'r623-ssm-lds-colour-model256k').glob('frontier-observation-*.json'))
o=read(observation);live=json.loads(o['stdout'])
assert o['actual_exit_code']==0 and live['supervisor_alive'] and live['release'] is None
assert live['plan_sha256']==state['active_runtime']['plan_sha256']
assert all(x['actual_exit_code']==0 for x in live['completed_cases'])
record=dict(schema='lie.qwen.hc-down-buffer-preparation.v1',
    status='CPU_STATIC_COMPLETE_GPU_QUALIFICATION_PENDING',
    passed_CPU_static=True,actual_GPU_test=False,actual_model_test=False,
    target='gfx1151',phase='prefill',shape=dict(M=320,K=10240,T=2048),
    axis='Original F16 operands through raw-buffer128 resources and 32-bit byte offsets',
    current_stage_cost_reference='docs/development/validation/qwen-fixed-path-intake-r624-2026-10-30.json',
    measured_stage_ms_per_chunk=88.020458,
    measured_stage_calls_per_chunk=96,stage_reference_scope='Closed R622 control diagnostic, 2048-token chunk',
    performance_delta=None,performance_eligible=False,normal_default_changed=False,
    bytes_per_second_not_measured=True,occupancy_not_measured=True,
    original_F16_bits=True,new_quantization=False,new_precision_narrowing=False,
    composition=a['composition'],build=b,resources=a['resources'],image=a['image'],
    exact_native_control_function_and_metadata=True,
    exact_native_descriptor_resources=True,independently_resolved_code_entries=True,
    original_descriptor_checker_failure=read(H/'descriptor-audit-correction.json'),
    CPU_CTests=7,CPU_static_self_check=v,
    thermal_results={n:read(H/n/'result.json') for n in
        ('build-thermal','audit-thermal','audit-corrected-thermal','verify-thermal')},
    source_provenance=dict(canonical='kernels/hip/qwen_flash/hc_down_f16_body.inc',
        canonical_sha256=a['composition']['canonical_sha256'],
        original_license_source='kernels/hip/qwen_flash/hc_down_f16.hip',
        upstream='Aristo94/GSQHalo.cpp',upstream_pin='5fc881b114c1ea130f5df6a30a98be2f8d397de6',
        upstream_file='ggml/src/ggml-cuda/mmb.cu',upstream_license='MIT',
        persistent_numerical_body_copy=False,existing_model_selection_unchanged=True),
    next_gate='Full GPU arrays/FP64/changed-input graphs and loaded-module identity before operator timing; use the existing native control and compare both outputs, then model caller only on numerical acceptance.',
    active_R623_observation=dict(path=str(observation.relative_to(R)),sha256=sha(observation),
        current_case=live['current_case'],last_completed_model_point=live['last_completed_model_point'],
        completed_cases=live['completed_cases'],progress_is_not_performance=True),
    new_GPU_scope_admitted=False,selected='R584',MTP_paused=True,future_grant=False)
receipt=R/'docs/development/validation/qwen-hc-down-buffer-preparation-r625-2026-10-30.json'
receipt.write_text(json.dumps(record,indent=2)+'\n')
report='''<!-- SPDX-License-Identifier: MIT -->
# R625: private HC-down operand addressing, CPU/static gates complete

**Seven CPU tests and the full-function audit pass. No GPU numerical or
performance test has run for this candidate.** R623 remains the sole active
GPU workload; R584 remains selected and MTP stays paused.

## Hypothesis and exact scope

The closed R622 control profile prices HC-down at 88.020 ms per 2048-token
chunk, across 96 calls. This is profiled component time, not model throughput
or physical DRAM traffic. R624 identifies 24 static global128 load sites and
80 vector carry-address packets in the current fixed-surface kernel.

The candidate changes only the representation of those original operand
addresses: two raw buffer resources with 32-bit byte offsets replace 64-bit
per-packet global pointers. The original W and X spans are 6,553,600 and
41,943,040 bytes. Both fit signed32 offsets; these extents do not establish a
bandwidth ceiling. Payloads remain the same eight F16 values per 16-byte load.
No requantization, new precision conversion, mirror or model mutation.

M320/K10240/T2048, tile64x32/BK256/NBUF1, grid5x64, 256 threads/wave32,
the two ordered K16 FP32 chains, scale0.25, SiLU, F32 publication followed by
RN-half, both outputs and all barriers remain unchanged. Nine exact source
edits compose reversibly over the sole canonical HC-down body. The original
ggml/GSQHalo MIT notice and pin5fc881b114c1ea130f5df6a30a98be2f8d397de6
remain in the included native source; no separate copied arithmetic body.

This is a distinct address-delivery hypothesis, not a retry of R497's slower
BK128 or160x64 geometry. It has a private qualification entry only. The actual
C17 fixed-surface/span owner is reused; normal model selection is untouched.
Unsupported shapes/tails are refused before enqueue. Accepted launch failures
remain failures and never trigger a native retry.

## Actual CPU checks

Three normal and three ASan/UBSan C17/C++20 tests plus one composition test pass:

- The existing C17 envelope rejects8212 invalid bindings in each mode.
- The actual private entry is exercised with both arms, default and borrowed
  streams, the original four pointers above4GiB and grid/block arguments.
  It rejects164 invalid bindings/modes per mode before enqueue; sticky launch
  failure causes exactly one enqueue and one error query, without retry.
- Every one of39,321,600 reached 16-byte load coordinates matches the original
  independent 64-bit row/stage expression. Every original W/X packet has the
  expected coverage, with no gap; all65,536 raw half patterns are preserved.
  There are24 invalid-coordinate refusals and1280 wrong-offset/role rejections.
  This is integer/raw-bit ownership validation, not CPU model inference.
- Reverse projection restores the original body exactly. Twenty missing,
  duplicated, already-transformed or invalid-source controls are rejected.

Three additional CMake controls reject empty, wrong or mixed GPU targets before
compiler/device discovery. Every frozen R623 source and staged input is
rehashed unchanged. All local build/test/audit work has GPU visibility masked,
nice10, at most two compiler jobs and a98C CPU ceiling; peakCPU88.5C.

## Actual complete-function static comparison

The native function bytes and full metadata match the exact current R622
control image. The original descriptor's resource bytes also match; both
module-relative code entries resolve independently to the correct ELF symbols.
The first audit wrongly required the entry displacement bytes themselves to
match after module layout changed and exited1. That source and log remain
retained. Correcting only this relocation comparison passes without rebuilding
or changing either numerical function.

| Static property | Native control | Candidate |
|---|---:|---:|
| Used VGPR | 138 | 126 |
| Descriptor reserved VGPR | 248 | 248 |
| Used SGPR | 17 | 25 |
| LDS bytes | 50688 | 50688 |
| Scratch/spills | 0 | 0 |
| Kernarg bytes/pointers | 32/4 | 32/4 |
| Full-function instruction packets | 598 | 577 |
| Full-function code bytes | 3652 | 3396 |
| Vector carry-address packets | 80 | 32 |
| Global128 / buffer128 load sites | 24 / 0 | 0 / 24 |
| WMMA / CTA-barrier sites | 2 / 3 | 2 / 3 |

The byte-covered ELF audit includes every return block and excludes alignment
padding. All original arithmetic, half conversion, output-store, LDS-load/store
and barrier instruction-class counts match. Fewer used vector registers do
not imply a smaller allocation: reservedVGPR is still248, and SGPR use rises.
These are static sites/packets, not dynamic counts, measured occupancy, bank
conflicts, throughput or a speedup percentage.

## Open GPU and model gates

Require complete F32 and half arrays, guards, FP64 witnesses, changed-input
graph replays, exact loaded image/symbol identity and deliberate wrong-output
rejections. Then measure the complete operator with both order strata and
retain every slow sample. Only a qualified operator proceeds to a shared-core
original-model comparison. No numerical claim follows from these CPU tests or
from inspecting a static object. No new GPU admission precedes R623's verified
closure and release.

[Machine-readable preparation and exact resources](../../../../../development/validation/qwen-hc-down-buffer-preparation-r625-2026-10-30.json).

- [Actual configure/build/CTest exits](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r625-hc-down-buffer-preparation/commands.json).
- [Exact seven-test log bytes](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r625-hc-down-buffer-preparation/CTest.log.raw.json).
- [Full ELF/ISA audit](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r625-hc-down-buffer-preparation/ISA-audit.json).
- [Source, target refusals and active-source preservation](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r625-hc-down-buffer-preparation/self-check.json).
- [Original audit failure and bounded correction](../../../../../../evidence/q2-ar-prefill-recovery-20261019/r625-hc-down-buffer-preparation/descriptor-audit-correction.json).
'''
(D/'HC-DOWN-BUFFER-PREPARATION-R625.md').write_text(report)
index=D/'LATEST-EXPERIMENT-TESTS.md';text=index.read_text()
text=text.replace('- **R625 is an unbuilt private HC-down source draft:** no CPU build, numerical\n  GPU qualification or throughput measurement has run for it. It is not an\n  accepted optimization and has not changed the selected model path.',
    '- **R625 CPU/static preparation now completes:** seven CPU/ASan/UBSan and\n  composition tests pass, plus full-function native preservation. No GPU\n  numerical qualification or throughput measurement has run for it; the normal\n  model path is unchanged. [Actual R625 gates](HC-DOWN-BUFFER-PREPARATION-R625.md).')
text=text.replace('| R625 private HC-down operand-buffer draft | No CPU build or GPU test yet;private source draft only | No numerical or performance claim | Unqualified;no model/default change or second GPU workload |',
    '| R625 HC-down operand-buffer preparation | Seven CPU/sanitizer/composition tests and full native-control/resource audit pass;no GPU run | Static packets598to577,usedVGPR138to126;reserved248 unchanged,SGPR17to25;no speed claim | CPU/static complete;numerical GPU and model gates open;R584selected |')
assert 'R625 is an unbuilt' not in text
index.write_text(text)
readme=R/'README.md';text=readme.read_text()
text=text.replace('result is pending. R624 is CPU analysis; the new private R625 HC-down draft has\nnot been built or tested. No default or precision change follows from a draft.',
    'result is pending. R624 is CPU analysis; R625 now passes seven CPU/sanitizer\ntests and full native-control preservation, with GPU qualification still open.\nNo default or precision change follows from static evidence.')
intro='''The [R625 private HC-down operand variant](docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-BUFFER-PREPARATION-R625.md)
completes CPU/static preparation: all39.3million packet coordinates, raw half
bits, actual four-pointer entry/refusals and seven normal/sanitizer/composition
tests pass. Native control bytes/metadata remain exact. Raw buffer128 delivery
reduces static packets598to577 and usedVGPR138to126, but reservedVGPR stays248
and SGPR rises17to25. No GPU speedup or numerical qualification is claimed.
R623 remains the sole live GPU scope; R584 selected, MTP paused.

'''
text=text.replace('The [R624 CPU fixed-path intake]',intro+'The [R624 CPU fixed-path intake]',1)
readme.write_text(text)
progress=R/'docs/PROGRESS.md'
entry='''## 2026-10-30 — R625 HC-down buffer operand: CPU/static complete

The private original-F16 HC-down variant changes only operand address delivery:
raw buffer128 resources and32-bit byte offsets over the sole canonical BK256
body. Shape/geometry, ordered arithmetic, both outputs and all barriers remain
exact. The existing C17 span/eligibility owner is reused; no model default,
new precision, quantization or GPU admission.

Seven normal/sanitizer/composition tests pass:39,321,600 original packet
coordinates, all65536raw-half patterns,8212C17binding refusals and164actual
entry refusals per mode,20source-composition negatives. Three wrong-target
controls refuse before compiler/device discovery. R623 frozen sources/inputs
remain unchanged. GPU-masked local CPU peak88.5C under98C.

Current R622native control function bytes/full metadata and descriptor resource
fields remain exact; each relative code entry resolves independently. The
first checker wrongly required module-relative entry displacement bytes to
match and exited1;source/log retained, bounded relocation correction passes
without any rebuild. Static usedVGPR138to126, reserved248unchanged,SGPR17to25,
LDS50688unchanged,scratch0,598to577packets,80to32carry packets. Arithmetic,
WMMA/barriers/LDS/output-store counts remain exact. This is not an occupancy,
bandwidth, numerical GPU or performance result.

Full GPU arrays/FP64/changed-input graphs/module and complete operator timing
remain next, after the sole active R623 comparison closes and releases.
R584selected,MTPpaused;overall2300PP/37AR goal remains open.

[Implementation, actual checks, resources and open GPU gates](benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates/HC-DOWN-BUFFER-PREPARATION-R625.md).

'''
progress.write_text(entry+progress.read_text())
state['r625']=dict(status=record['status'],receipt=str(receipt.relative_to(R)),
    report=str((D/'HC-DOWN-BUFFER-PREPARATION-R625.md').relative_to(R)),
    CPU_CTests=7,new_GPU_scope_admitted=False,numerical_GPU_qualified=False,
    performance_assessed=False,normal_default_changed=False)
state['parallel_CPU_completed_block']='R625: private HC-down raw-buffer128 operand-address preparation;7CPU/sanitizer tests and exact current native/metadata/resource audit complete. Numerical GPU/performance qualification pending.'
state['next_CPU_action']='Prepare the complete HC-down raw-buffer qualifier against the exact current native control,including full F32/half arrays,FP64,changed graphs and loaded-image capture;no new GPU scope until R623 verifies release.'
state['r623']['latest_verified_frontier_observation']=dict(path=str(observation.relative_to(R)),
    sha256=sha(observation),current_case=live['current_case'],
    last_completed_model_point=live['last_completed_model_point'],completed_cases=live['completed_cases'],
    supervisor_alive=True,observation_is_not_performance_qualification=True)
state['updated_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
(E/'CURRENT.json').write_text(json.dumps(state,indent=2)+'\n')
print(json.dumps(dict(published=True,CPU_static_only=True,CPU_CTests=7,
    active_R623_case=live['current_case'],last_completed_point=live['last_completed_model_point'],
    numerical_GPU_qualified=False,performance_assessed=False,selected_unchanged=True)))
