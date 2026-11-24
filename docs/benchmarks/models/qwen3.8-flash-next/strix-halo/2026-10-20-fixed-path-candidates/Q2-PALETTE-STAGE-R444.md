<!-- SPDX-License-Identifier: MIT -->
# Cooperative Q2 palette publication — R444 private preparation

The selected R420/R421 trace charges150.169ms/48calls at8K to original Q2_K
down,142.449ms at16K and149.436ms at256K. Actual shape is M2560/logicalK640/
physicalK768, BM128/BN48/BK2,256threads/eight wave32. The current family is
already a scaled-half palette implementation; this is not a new quantizer.

## One reconstruction-owner hypothesis

Each K64 CTA stage has512affine groups:128weight rows times four K16groups.
Native cooperative producers publish two F32 coefficients (eight bytes) per
group; both half-wave consumers independently construct the same four F16
values. The private producer computes those exact existing four rounded values
once and publishes them in the same eight-byte slot. Consumers load both
32-bit words and use the original unchanged code selectors.

Source palette evaluations per stage fall1024to512, constructed half values
4096to2048. There are ten K64stages. These are source work counts, not measured
instructions, DRAM traffic, occupancy or a speed prediction. Original global
codes/scales/activation fetches, prefetch lookahead, LDS capacity/coordinates,
barriers, ordered K16WMMA, live16 suppression, inverse scatter and half epilogue
stay. F32 coefficient rounding is retained before the identical fmaf/RN
expressions. No coefficient is independently narrowed; the four outputs were
already F16 in the native reconstruction. No new model layout/mirror, allocation,
pass, quantization or precision conversion is introduced.

This differs from R170's adjacent-lane raw-code exchange, R333's within-wave
fragment reconstruction/exchange and R434's temporal raw-code caching. Their
negative results remain scoped; none is retried unchanged.

## Actual source/CPU/ISA evidence

The actual HIP code uses shared C17 producer/consumer slot helpers. Independent
CPU coordinates check512unique writes and1024reads per basis, with all256code
patterns and16bit bases:16,777,216coordinate/selector comparisons per mode.
Three wrong row/group/half-word maps are rejected. Eight normal/sanitized CTests
pass, including the original C17 eligibility/dispatch and the actual private
entry's twelve arguments/grid/stream,18pre-enqueue refusals and launch-error
propagation. CPU map tests are not floating-point GPU arithmetic evidence.

All42native function bodies/full metadata and the R433private numerical shader
remain exact. The private function retains the original96-byte argument ABI,
12static WMMA and8static barrier instructions. Full-function ISA coverage passes.

| Resource | Native | Private |
|---|---:|---:|
| Instruction packets |2641|2641|
| VGPR / SGPR |96 / 38|97 / 38|
| LDS bytes |18560|18560|
| Private bytes / spills |0 / 0|0 / 0|

Static conversion/mixed-FMA/store instructions move, but total packets do not
fall and one more VGPR is used. Neither the intended source reuse nor a compile
pass establishes a speedup. Local work is GPU-masked,nice10/max two jobs,
CPU peak92.500C under98C. Normal R420bench/server/model archive hashes remain
unchanged; no .157work or model payload operation follows from preparation.
The last actual owned release is R443. MTP optimization stays paused.

## Remaining gates

Bind these exact selected/private modules to the full original Q2_K/F16 array
and independent FP64 oracle, sparse/skewed/empty experts, nonpadded tails,
unaligned output, zero input, changed-input graphs and actual twelve arguments,
immutable operands and complete loaded storage. Measure complete operator
latency with matched conditioning and balanced order. Only a qualified positive
proceeds to common model integration and canonical PP2048/chunk2048/TG128
corpus-walk and ordinary-AR guards before automatic selection.

P03,2300PP/37AR, original-F32 fidelity/task quality and serving remain open.
[Structured preparation](../../../../../development/validation/qwen-q2-palette-stage-preparation-2026-10-27.json).
