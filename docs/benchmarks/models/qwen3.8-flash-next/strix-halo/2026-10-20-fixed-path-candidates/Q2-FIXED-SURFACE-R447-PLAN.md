<!-- SPDX-License-Identifier: MIT -->
# Q2 fixed caller surface — R447 complete-operator scope

Frozen run `lie-q2-fixed-surface-20261027-r447`, plan SHA256 `672fc6f170e8d8effb5bf12cd06efe69bc80d598afd10b261855c74879c1a41d`.
The exact selected R420 numerical object and private R446 object are linked
without recompilation. Full embedded modules and function extents match the
actual ISA audit. Normal R420/R421 and paused MTP remain unchanged.

One compile-time/runtime-surface axis differs. The current C17 scaled-half Q2
caller already fixes M2560/K640, aliases its row maps, supplies null optional
gate/alternate-output pointers and writes half output. Specialize those facts
while retaining original cooperative code/scale/activation loads, native palette
rounding, lookahead, K16 WMMA order, LDS, masks, inverse scatter and both aligned
and unaligned output branches. Do not combine the R444 palette-owner change.
No new precision narrowing, quantization, allocation, model mirror or algorithm.

Actual static packets decrease2641to1303, kernel argument segment96to56bytes,
SGPR38to29; VGPR96/LDS18560/zero scratch/spills remain. These are compiled-body
counts, not dynamically executed savings or a throughput claim.

## Numerical and timing contract

Exactly33complete guarded half-output pairs and1056encoded FP64 witnesses;
Q2_K M2560/logicalK640/physicalK768,512experts,BM128/BN48/BK2,256threads/wave32.
Retain sparse/empty/skewed routes, tails, nonpadded descriptors, unaligned half
outputs, independent zero inputs and all3,806,766,372uncompressed array bytes.
Original complete-array/FP64/timing helpers remain AST-identical. Three CPU
reader groups pass, including refusal of wrong actual12parent/7private argument
values, missing/wrong graph dependency, wrong loaded modules and old schemas.
Six normal/sanitizer entry/caller tests pass before this component preparation.

Three changed-input graph replays must prove the actual parent-to-private edge
and live12/7argument frames. Both complete loaded images must match frozen pins.
Uniform40rows/expert and sparse/skewed distributions each run eight AB/BA pairs,
first two declared warmups, six measured. Each arm has two equal conditioning
calls and eight full eager-stream calls. Wall timing includes enqueue and stream
synchronization; copies/oracles/archival/graph capture are outside timing.
Compare every output after every timing pair. Keep all warmups and slow samples;
no minimum gain cutoff. This measures a synthetic operator, not model PP/TG.

## Bounded ownership and acceptance

Eight pinned staged files; one GPU-masked identity, fixture<=900s, CPU review<=600s,
whole<=1800s,CPU<=100C,16GiB RAM/storage floors. R445 strong/release, complete
CPU replay and external retirement verify. Fresh boot/registry/KFD/model-stat/
RAM/storage/thermal reads pass; the runner repeats them before stage/admission.
Eighteen owned helpers/main flow stay exact;57method refusals,16fresh-state
refusals and preservation of child exit7 pass under local98C supervision.
Standing leases=[]/owner-waived-five-fds; no waived-lock operation/future grant.

No model inference/hash/conversion/mutation, remote build/install/tuning,
service or foreign cleanup. Full hashes, two owned scans, strong closure,
release, independent external scans and complete saved-array CPU replay remain
mandatory. A qualified benefit must still pass the common model caller and
canonical PP2048/chunk2048/TG128 corpus-walk/ordinary-AR guards before default
selection. Original-F32 fidelity/task quality and2300PP/37AR remain open.

[Source/CPU/ISA preparation](Q2-FIXED-SURFACE-R446.md).
