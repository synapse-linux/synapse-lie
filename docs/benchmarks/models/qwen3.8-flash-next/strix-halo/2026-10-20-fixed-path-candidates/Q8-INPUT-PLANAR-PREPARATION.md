<!-- SPDX-License-Identifier: MIT -->
# Two-wave Q8 input: private lossless planar preparation — R364

One new load-layout instance of the **current** two-wave ordinary-AR input
kernel; not the historical scalar control or prefill SSM. R363 prices its48
calls at8.800645ms in one diagnostic decode step:36atM16384/K2560 and12at
M13312/K2560. This is not repeated TG128 throughput or a DRAM ceiling.

Native and private kernels share the extracted original numerical body:
64threads, two alternating K8 producers, independently rounded products,
ten ordered F32 FMAs and native32-lane DPP reduction. Only Q8_0 weight loads
change, from34-byte blocks to the existing bit-copy code/scale planes.
Q8_1 activations, values and arithmetic remain unchanged. No new model caller,
automatic selection, precision conversion or GPU run is introduced.

## CPU and compiler evidence

Two C17 CTests pass normal and ASan/UBSan with leak detection enabled. Each
checks92 rejected bindings without publishing a plan,1280 exact K-word owners
and65536 CPU scale-bit roundtrips. This is not execution of the GPU pack.
The normal vector image is bound to the actual saved selected R361 product:
all96 native device bodies/ABI/resources and12 public host bodies stay exact.
The private object preserves these and adds exactly one numerical entry.
Local work is GPU-masked/nice10/j2; CPU peaks77.000,84.500 and79.375C.

The compiler audit **corrects the initial hypothesis**: native code already
uses64-bit code loads. Both kernels contain ten static global64-bit load
packets, including unchanged activation loads. Source16-bit reconstruction
does not imply extra emitted reconstruction instructions. Alignment/coalescing
remains a timing hypothesis.

|Image|Static packets|Function bytes|VGPR|SGPR|LDS bytes|Private bytes|
|---|---:|---:|---:|---:|---:|---:|
|Current native|175|1036|36|11|2560|0|
|Initial signed planar pointers|245|1460|35|12|2560|0|
|Unsigned full word index|218|1356|34|12|2560|0|
|Prepared row-base planar instance|207|1252|36|15|2560|0|

Inventories cover exact ELF function extents, all return blocks and no trailing
padding. Both final kernels have one CTA barrier and zero scratch packets.
The candidate adds32 static packets/four SGPRs; no speedup, occupancy or
transaction reduction is established. Earlier attempts and results remain.
Explicit native/private pointer ABI is24/32bytes respectively.

## Preparation and memory

|Shape|Tensors|Original bytes/tensor|Mirror code bytes|Mirror scale bytes|
|---|---:|---:|---:|---:|
|M16384/K2560|36|44,564,480|41,943,040|2,621,440|
|M13312/K2560|12|36,208,640|34,078,720|2,129,920|

All48 proposed mirrors add **2,038,824,960bytes**; original+mirror storage is
4,077,649,920bytes for these tensors. Unique weight bytes per step do not
change. The normal model currently allocates none of these mirrors. Later
integration must charge packing, both representations and context-dependent
headroom through the shared C17 lifetime owner, without per-token repacking.

## Remaining acceptance

- [ ] Actual GPU pack bits/guards/tails, including all65536 scale patterns.
- [ ] Full outputs at both shapes, encoded FP64 witnesses, deliberate error
  controls and immutable original/mirrored operands.
- [ ] Changed-input replay and exact symbols/arguments/banks/dependencies in
  diagnostic **and actual timing** graphs; loaded whole HSA image binding.
- [ ] Complete operator timing rotating three distinct matrices per shape;
  marked warmups/all pairs and separately measured pack cost/memory.
- [ ] If useful, budgeted actual shared-model ordinary-AR integration followed
  by canonical PP2048/TG128. Native prefill/MTP fallbacks remain.

Normal R361 and accepted HC defaults remain unchanged. Broader P01/P05 and
2300PP/37AR remain open; MTP optimization stays paused.
[CPU/compiler record](../../../../../development/validation/qwen-q8-input-planar-preparation-2026-10-25.json).
