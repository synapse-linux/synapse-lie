<!-- SPDX-License-Identifier: MIT -->
# Native cooperative Q2 fixed runtime surface — R446 private preparation

The selected R420/R421 Q2-down caller already passes M2560/K640, one row map
twice, null gate and null alternate-half destination. Its original kernel
nevertheless accepts twelve runtime arguments. The private instance binds
those known values and exposes seven live pointers. It retains native
cooperative code/affine/activation transport, lookahead, palette construction,
LDS layout, ordered K16 WMMA and inverse/half publication. R444's palette-owner
change is not combined. No model format, precision or algorithm changes.

This is the exact currently reached Q2_K/type10,M2560/logicalK640/physicalK768,
BM128/BN48/BK2/eight-wave32 envelope. The existing C17 eligibility/binding/grid
gate remains the entry contract. Other shapes are not admitted. Aligned vector
output and the original unaligned fallback remain; no alignment restriction is
introduced to avoid the harder output case. Old wave-local Q2 work also fixed
M/K but removed cooperative staging; that does not isolate this surface axis.

The current retained trace charges150.169ms/48calls at8K,142.449ms at16K and
149.436ms at256K. These remain attribution, not a new throughput measurement.
Original null-guarded branches are not labelled as measured dynamic compute.

## Compiled and CPU evidence

All42native function extents/full metadata and both prior R433raw-code and
R444palette shaders remain exact. One private numerical function is added.
The new complete function has seven global-buffer arguments at offsets0..48,
each eight bytes. The actual private host entry compiles with seven exact
arguments/stream/grid, four tile inventories,18pre-enqueue refusals and launch
error propagation. Six normal/ASan/UBSan/LSan CTests pass, including original
C17 eligibility and original dispatcher tests. They are CPU contracts, not
floating-point GPU qualification or allocation-extent proofs.

| Static property | Native | Private |
|---|---:|---:|
| Instruction packets |2641|1303|
| VGPR / SGPR |96 / 38|96 / 29|
| LDS bytes |18560|18560|
| Private bytes / spills |0 / 0|0 / 0|
| Kernarg bytes / argument count |96 / 12|56 / 7|
| WMMA instructions |12|12|
| Whole-function barrier instructions |8|2|
| Whole-function exponential instructions |24|0|

The omitted static branches include alternate output/SiLU paths that this
caller does not use. Native cooperative loop barriers remain; the reduction
in whole-function barrier count is not a claim of fewer required per-stage
synchronizations. Global instruction and address counts also fall, but static
counts do not establish physical bytes, dynamic traffic, occupancy or speed.
The constant K loop retains12static WMMA instructions; full numerical GPU
proof remains necessary before using the private entry in a model.

Local compilation/CPU/ISA work is GPU-masked,nice10/max two jobs,CPU peak77.250C
under98C. Normal R420bench/server/archive hashes remain exact. No .157stage,
job/lease/waiter/reservation or model operation; last actual release is R445.
MTP optimization stays paused.

## Remaining gates

Bind the exact objects to complete original-Q2/F16 arrays and encoded FP64,
sparse/empty experts, tail/nonpadded/unaligned/zero cases and changed-input
graphs. Verify the real twelve-versus-seven borrowed arguments and graph edge,
whole loaded modules, immutable inputs and matched complete operator latency.
Only a qualified positive proceeds through common model entry and canonical
PP2048/chunk2048/TG128 corpus-walk/ordinary-AR guards before normal selection.
P03,2300PP/37AR, original-F32 fidelity/task quality and serving remain open.

[Structured preparation](../../../../../development/validation/qwen-q2-fixed-surface-preparation-2026-10-27.json).
