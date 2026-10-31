# SPDX-License-Identifier: MIT
"""Publish the actual CPU/compiler checkpoint without claiming a GPU result."""
import hashlib,json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parents[2];E=H.parent
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
a=read(H/'static-audit.json');b=read(H/'build-result.json');q=read(E/'r666-current-q8-decode-intake/intake.json')
assert a['passed']and b['passed']and q['passed']and a['wide_LDS_pair_instructions_realized']
assert len(a['complete_current_native_functions_unchanged'])==96
D=R/'docs/benchmarks/models/qwen3.8-flash-next/strix-halo/2026-10-20-fixed-path-candidates'
report='''<!-- SPDX-License-Identifier: MIT -->
# R666/R667: current Q8 decode intake and paired LDS transport

R666 prices the largest reached Q8 input kernel from the complete closed R662
traces. R667 implements one distinct private LDS layout and passes its actual
local HIP build, five focused CPU/sanitizer CTests and full-function ISA audit.
**GPU numerical execution, loaded-module verification, operator timings and
model PP/TG remain untested for this candidate. It is not selected.**

## Current reached shapes and cost

The current selected two-wave input kernel costs 8.775967 ms,25.6403% of the
single observed diagnostic decode step. It launches36times at M16384/K2560
and12times at M13312/K2560. Each uses64threads,one CTA/output row,original
34-byte Q8_0 blocks and36-byte Q8_1 input blocks. This is one diagnostic step,
independently confirmed by48router and48combine calls;not TG128 throughput.

| Shape M, K2560 | Calls/step | Original weight bytes/call | Unique input bytes |
|---:|---:|---:|---:|
| 16384 | 36 | 44,564,480 | 2,880 |
| 13312 | 12 | 36,208,640 | 2,880 |

The two shapes total2,038,824,960 unique logical weight bytes/step. Their
ratio to traced duration is a requested-weight rate,not physical DRAM traffic
or a measured bandwidth ceiling. The vocabulary's675,430,400bytes/2.853125ms
is another logical-rate observation,not a hardware limit. Input reuse,scale
consumer duplication and cache transactions are not silently priced as DRAM.

Historical row-pair,parallel-row,compact-scale,hoisted-scale,local-owner and
buffer-address negatives remain hash-pinned. None is rerun unchanged. The
new instance interleaves each original F32 product and F32 activation scale
in one aligned float2 LDS slot. It changes neither stored weight/input bytes,
global loads,producer ownership,ordered ten-FMA accumulation,native wave
butterfly,output grid nor the one required CTA barrier. Allocation is still
2560bytes/CTA. No additional quantization or precision narrowing is introduced.

## Actual compiled change

| Complete function | Current parent | Private paired transport |
|---|---:|---:|
| Static instruction packets | 175 | 154 |
| Complete function bytes | 1036 | 888 |
| Used VGPR / SGPR | 36 / 11 | 35 / 11 |
| LDS bytes | 2560 | 2560 |
| Private scratch / register spills | 0 | 0 |
| Static LDS stores | 10 x32bit | 5 x64bit |
| Static LDS loads | 20 x32bit | 10 x64bit |
| CTA barriers | 1 | 1 |
| Kernarg bytes / original pointer args | 24 /3 | 24 /3 |

Both VOPD arithmetic slots are counted:10DP4A,6F32multiply,9FMAC and the
same2ordinary/3DPP adds remain. All96native device functions and complete
metadata are exact against both the independently built control and the
actual selected normal R654 executable's vector module. No host/model/normal
numerical body is replaced. The private device body is generated reversibly
from the canonical shared source;there is no second persistent numerical copy.
Fewer static instructions and one fewer used VGPR do not prove occupancy,
bandwidth or latency improvement. This mechanism requires an actual GPU test.

## Actual tests and preserved preparation failures

Five CTest groups pass:actual3-pointer enqueue/error/refusal recording and
original C17 vector policy in normal and ASan/UBSan/LeakSanitizer modes,plus
the reversible-composition/anchor-mutant/bit-transport suite. Both reached
shapes,40pre-enqueue refusals and actual enqueue-error preservation are checked.
The transport proof covers every320pair slot,one producer per slot,8-byte
alignment and arbitrary F32bit payloads;it is CPU-only,not an FP64 GPU oracle.

The first configure correctly refused an ambiguous generated variable name
already present in another inactive canonical branch. Original source/log and
exit1 remain;the corrected private name passes the same strict reversibility
gate. Initial ISA analysis looked for older ds_write/ds_read spellings while
LLVM22 emits ds_store/ds_load,and incorrectly recorded mechanism=false. That
initial derived record remains. The corrected reader checks both dialects,
asserts the exact native/paired operation counts and verifies complete ELF
function bytes. No numerical source/build or GPU request was changed for it.
Local CPU peak94.875C is below the98C build guard. No GPU/model/remote work,
service,install,tuning,cleanup,lease operation or future grant occurs here.

## Remaining gate

Link the exact audited object into the shared complete Q8 fixture;retain all
original full-array/FP64/guard/tail/refusal/changed-input graph checks and both
actual loaded functions. Freeze one bounded fresh .157 operator comparison
with both reached shapes,equal conditioning,three weight banks and all AB/BA
samples. Do not infer model t/s from operator milliseconds. Only a supported
GPU result may justify a shared-model caller and later matched PP2048/TG128
corpus-walk qualification. Normal R654 remains selected,MTP optimization paused;
the2300PP/37ordinaryAR objective is still open.

[Latest completed actual GPU result](SSM-K32-LOOP-COMPONENT-R665.md).
[Current complete phase table](CURRENT-PHASE-COSTS-R663.md).
'''
(D/'Q8-PAIRED-TRANSPORT-PREPARATION-R667.md').write_text(report)
record=dict(schema='synapse-lie.q8-paired-transport-preparation.v1',passed=True,
    preparation_only=True,GPU_used=False,model_inference=False,CPU_CTests=5,
    native_function_count=96,complete_native_metadata_exact=True,
    source_sha256=a['source_sha256'],objects=b['objects'],images=a['images'],
    actual_LDS_operations=a['actual_LDS_operations'],wide_LDS_realized=True,
    current_normal_binary=a['selected_normal_binary'],current_normal_vector_image=a['current_normal_vector_image'],
    actual_GPU_numerics_verified=False,actual_GPU_graphs_verified=False,
    operator_performance_measured=False,model_performance_measured=False,
    model_caller_integrated=False,default_enabled=False,normal_R654_unchanged=True,
    MTP_paused=True,future_grant=False,evidence_root=str(H.relative_to(R)),
    remaining='Exact-object complete GPU fixture/graphs/images/paired operator gate before any model/default integration')
(R/'docs/development/validation/qwen-q8-paired-transport-preparation-2026-10-31.json').write_text(json.dumps(record,indent=2)+'\n')
provenance=dict(SPDX_License_Identifier='MIT',source_pin='f783fedb9bea2ec7de941f6da4e02f4a4596b29e',
    parent_provenance=['third_party/gufo/qwen-vector-port.json','third_party/gufo/qwen-q8-k-cooperative.json'],
    source_notice='third_party/gufo/LICENSE and third_party/gufo-NOTICE retained',
    base_commit='827b29c8d',origin='One reversible LDS field-layout edit over the selected two-wave Q8 body; original Q8 values and numerical algorithm retained',
    source_sha256=a['source_sha256'],variant='q8.k.paired.transport.v1',target='gfx1151/wave32',
    regime='ordinary singleton non-MTP decode',shape=dict(m=[16384,13312],k=2560,rows=1,threads=64),
    symbols=a['symbols'],selected_native_functions_exact=96,CPU_static_qualified=True,
    actual_candidate_GPU_launch_verified=False,GPU_numerically_qualified=False,
    model_caller_integrated=False,performance_measured=False,default_enabled=False,
    fallback_reason='Private CPU/ISA preparation only;complete GPU numerical/operator gate remains open')
(R/'third_party/gufo/qwen-q8-paired-transport.json').write_text(json.dumps(provenance,indent=2)+'\n')
current=read(E/'CURRENT.json')
current.update(latest_completed_block='R666 current reached Q8 shape/byte intake and R667 paired-LDS private implementation complete:5CPU/sanitizer CTests,actual HIP build,96native functions/fullmetadata exact,wide LDS instructions realized. No new GPU run or performance claim.',
    next='Build the exact R667 object into the complete shared Q8 numerical/graph/timing fixture,then freeze a fresh bounded .157 operator comparison for both real shapes. Preserve all prior negatives and same arithmetic;no model/default change before actual qualification.',
    previous_goal_turn_classification='progress:827b29c8d completed R663-R665 real GPU result and committed evidence',
    current_goal_turn_classification='progress:R666 current source pricing and R667 implemented/compiled5CPUtests/96function full ISA audit',
    owned_gpu_work_remaining=False)
current['r666']=dict(passed=True,CPU_only=True,evidence=str((E/'r666-current-q8-decode-intake/intake.json').relative_to(R)),
    ms_per_diagnostic_step=q['target']['ms_per_unit'],share_percent=q['target']['share_percent'],
    original_logical_weight_bytes=q['total_unique_logical_weight_bytes'],measured_physical_ceiling=False)
current['r667']=dict(passed=True,preparation_only=True,GPU_used=False,CPU_CTests=5,native_functions_exact=96,
    report=str((D/'Q8-PAIRED-TRANSPORT-PREPARATION-R667.md').relative_to(R)),
    static_audit=str((H/'static-audit.json').relative_to(R)),wide_LDS_realized=True,
    GPU_numerics_open=True,operator_timing_open=True,model_caller_open=True,normal_default_changed=False)
(E/'CURRENT.json').write_text(json.dumps(current,indent=2)+'\n')
print(json.dumps(dict(passed=True,preparation_only=True,normal_R654_unchanged=True,new_GPU_work=False)))
