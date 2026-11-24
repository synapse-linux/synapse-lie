<!-- SPDX-License-Identifier: MIT -->
# R624: current fixed-path cost and HC operand intake

This is a CPU-only intake of closed R622 traces and the exact control
executable. No kernel is added,compiled,selected or run. R623 remains the only
active GPU scope on existing driver48992. No new performance result,hardware
ceiling or occupancy benefit is claimed;R584 stays selected and MTPpaused.

## Current measured prefill budget

The control8K diagnostic has four actual2048-token chunks. Every model prefill
row is classified by the hash-bound R606rules;the exact new SSM symbol maps to
its independently qualified native family only for aggregation.55actual kernel
names per arm are retained;unknown names fail,not become zero-cost Other.
Both arms' counts/durations and the complete union/gap/overlap/span totals match
the frozen R622review exactly. The single diagnostic decode step is excluded
from this prefill table;it is not evidence for sustained AR cost. R606 remains
the separately labelled256-step AR reference.

| Family | ms per2048 chunk | Share | Dispatches per chunk |
|---|---:|---:|---:|
| routed experts and preparation | 376.429 | 29.424% | 288 |
| HC projection and mixing | 304.626 | 23.812% | 292 |
| dense Q8/F16 matrix projection | 304.339 | 23.789% | 218 |
| GDN and PLE recurrent state | 122.026 | 9.538% | 257 |
| attention and indexer | 107.855 | 8.431% | 117 |
| Q8 and small dense projection | 47.798 | 3.736% | 82 |
| Q8 activation quantization | 5.257 | 0.411% | 25 |
| normalization | 4.941 | 0.386% | 15 |
| expert router | 3.007 | 0.235% | 48 |
| activation and casts | 1.355 | 0.106% | 4 |
| expert counts and combine | 0.804 | 0.063% | 49 |
| embedding | 0.442 | 0.035% | 1 |
| runtime buffer operations | 0.427 | 0.033% | 242 |

HC plus dense account for47.601% of this profiled kernel time;with routed work,
the three families account for77.026%. These stage labels describe execution,
not checkpoint bit width:non-routed work includes different original formats
and state operations. Do not call the whole fixed structure F32 or Q8.
[Every family in both arms](FIXED-PATH-INTAKE-R624-FAMILIES.csv) and
[all110arm/kernel rows](FIXED-PATH-INTAKE-R624-KERNELS.csv) remain explicit,including per-dispatch mean/p95 distributions. Complete phase
kernel/union/gap/overlap/span values are retained in the receipt;trace interval
coverage is separate from unmeasured hardware busy percent.
Instrumented milliseconds are not unprofiled PP/TG or measured DRAM traffic.

## Actual HC resource depth and caller

HC down costs88.020ms/chunk over96actual calls/chunk,0.916880ms/call.
HC MoE update costs72.330ms/chunk over46calls,1.572398ms/call. Their full ELF
functions are uniquely bound to the exact R622control executable's static
images and reached trace names;only the SSM image was actually captured by
that run. No runtime-loaded HC image capture is claimed by this intake.

| Kernel | Used VGPR | Descriptor/trace reserved VGPR | LDS bytes | Scratch | Full ELF packets |
|---|---:|---:|---:|---:|---:|
| HC down fixed surface | 138 | 248 | 50688 | 0 | 598 |
| HC MoE half issue fence | 91 | 96 | 20992 | 0 | 2947 |

Both are256thread/wave32. The decoder checks all function bytes and return
blocks,excluding alignment padding. The HC-down descriptor matches the trace's
248VGPR and50,688LDS bytes.138used does not mean138allocated or prove higher
occupancy. Do not retune allocation or infer a bandwidth limit from that gap.

The actual model archive has one unresolved call from`executor.cpp.o`to
`lie_hip_qwen_hc_down_fixed_surface`. The retained source recipe identifies
`HcMixPrepared`attention/FFN paths and shared C17 eligibility. The HIP entry
calls`lie_qwen_hc_down_fixed_surface_plan_make`,which fixes2048rows over the
common checked F16/span/alignment/non-overlap owner and launchesgrid5x64.
The kernel already has only four pointers/32kernarg bytes and caller constants
M320/K10240/T2048,64x32tile,BK256,NBUF1. Another scalar-shape wrapper would
repeat existing specialization.

The first callsite audit mistakenly expected the older SSM caller object's
name`kernels.hip.cpp.o`;it exited1. Its source/log are preserved. Correcting
that expectation to the actual`executor.cpp.o`,matching the source recipe,
passes. No model/runtime code or GPU command was changed or repeated.

## Distinct next axis,not a geometry retry

The HC-down body has24static`global_load_b128`sites and40each of
`v_add_co_u32`/`v_add_co_ci_u32_e64`:80static address-carry packets. Its two
WMMA sites and three CTA-barrier sites live inside repeated loops;these are
static sites,not dynamic instruction/barrier counts or a speedup percentage.

A concrete next hypothesis is to retain16-byte payloads and specialize only
the operand address representation to raw buffer128loads with32-bit byte
offsets. Original W is6,553,600bytes and X is41,943,040bytes for the reached
shape,both below the unsigned32bit offset range. These are operand extents,
not a measured physical-byte count or achieved bandwidth. The current SSM
raw-buffer primitive is an implementation reference for the compiler API,
not qualification of this different HC path.

Keep the exact original F16 bits,two ordered K16 FP32 chains,scale0.25,SiLU,
F32 publication then RN-half,both outputs,all barriers,geometry and borrowed
stream/error semantics. No permanent mirror,quantization or new precision.
The expected benefit is lower integer address/dependency work;its size and
any compiler resource effect are unmeasured. First require exact native control,
reversible source composition,CPUoffset/raw-bit checks and full ISA/spill audit;
then complete operator/FP64/graph/loaded-module GPU gates after R623 releases.
No kernel implementation or GPU admission is provided by this record.

R497's BK128/160x64 reuse trials remain negative(+27.227% against its selected
control,0/12faster pairs). Do not retry those unchanged variants. That result
neither qualifies nor vetoes this separate fixed-tile address-delivery axis.

[Complete machine-readable intake and proposed gate](../../../../../development/validation/qwen-fixed-path-intake-r624-2026-10-30.json).
Source R622plan:`a2eb512d2d1c9c976fa4dd79fc7bee05c6bc214c8f976e25bca6d3ac68b55353`.
Control binary:`7b786af8f24b99c5672bd4a4eb08d897d28a134fa4d7d121213707322071a7d7`.
No new GPUwork,host tuning,model access/conversion or future grant.
