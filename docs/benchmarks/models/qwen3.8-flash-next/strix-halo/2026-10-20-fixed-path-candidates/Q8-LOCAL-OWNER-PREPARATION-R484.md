<!-- SPDX-License-Identifier: MIT -->
# Original-Q8 wave-local product transport — R484 preparation

R466 sustained ordinary AR attributes 14.101556ms/41.447% to dense Q8 at8K;
HC is6.983315ms/20.525%,vocabulary Q8 is2.865911ms/8.423%.
These are historical profiler costs over the unchanged native AR family,
not new throughput, physical DRAM traffic, measured occupancy or a bandwidth ceiling.
R483 confirms48stack calls of the existing two-wave fixedK2560 native symbol.
The selected R482 vector object SHAa008486b... and all96complete native GPU
functions/full metadata are byte-identical to the rebuilt comparison spine.

The existing hot path already specializes K2560 and unrolls ten K groups.
This private candidate changes only local product transport: wave0 retains its
five rounded F32 products and widened original scales in registers; wave1
publishes five groups to LDS. The consumer keeps the same ten ordered source
FMA operations and native32-lane butterfly. Q8_0 weights,Q8_1 input,DP4A,
64thread CTA,three pointer arguments and one barrier are unchanged.
No new quantization, precision narrowing, weight mirror or allocation.

| Static full-function metric | Selected native | Private candidate |
|---|---:|---:|
| Instruction packets | 175 | 153 |
| VGPR | 36 | 35 |
| SGPR | 11 | 11 |
| LDS bytes | 2560 | 1280 |
| Private memory/spills | 0 | 0 |
| LDS load/store packets | 20/10 | 5/5 |
| Integer dot4 operations | 10 | 10 |
| F32 multiply/FMAC operations | 6/9 | 6/9 |
| Barrier | 1 | 1 |

LDS packets may encode multiple values; this table counts actual instruction
packets, not scalar values or dynamic bytes. VOPD arithmetic counts both sides.
The zero-initialized first source FMA compiles to multiply in both arms; nine
remaining FMAs compile to FMAC. The first audit incorrectly searched for ten
`v_fma_f32` instructions and failed; its actual exit and observations remain.
The first implementation produced269packets/42VGPR from per-group register
merges. Its source,object and full images are retained. Publishing once outside
the producer loop removes those merges without changing the arithmetic.

Six CPU tests pass,including ASan/UBSan/LSan outside ptrace with leak detection.
The address-only transport fixture checks65,536bit patterns and20,971,520each
local reads/peer reads/peer writes; it performs no CPU model forward.
The actual included entry passes both reached shapes,40pre-enqueue refusals,
three borrowed pointers,64threads and unchanged sticky-error propagation.
The complete GPU qualifier is linked to the exact audited97-function module.
Three rejecting reader groups pass; the unchanged full encoded-array/FP64
reader and one-row graph contract remain the numerical oracle.

No GPU was used. No performance or numerical qualification is claimed yet.
R482 stays selected and MTP remains paused. A complete numerical/graph/module
and matched operator comparison is next; only a favorable qualified component
can enter the shared C17 model caller and canonical model comparison.
