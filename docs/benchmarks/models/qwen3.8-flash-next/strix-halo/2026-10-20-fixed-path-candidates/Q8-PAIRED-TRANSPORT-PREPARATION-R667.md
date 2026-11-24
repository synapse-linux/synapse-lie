<!-- SPDX-License-Identifier: MIT -->
# R666/R667: current Q8 decode intake and paired LDS transport

R666 prices the largest reached Q8 input kernel from the complete closed R662
traces. R667 implements one distinct private LDS layout and passes its actual
local HIP build, five focused CPU/sanitizer CTests and full-function ISA audit.
This preparation checkpoint itself had no GPU numerical,loaded-module or
timing result. [R668 actual GPU follow-up](Q8-PAIRED-TRANSPORT-COMPONENT-R668.md)
now closes that separate gate:all numerical checks pass,no supported latency
benefit,private option OFF. No model PP/TG or normal selection follows.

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

## Gate recorded at preparation, now completed by R668

R668 above completes this operator gate with no supported gain. The following
was the frozen next step at R667;no model caller follows the negative result.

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
