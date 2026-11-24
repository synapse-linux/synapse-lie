<!-- SPDX-License-Identifier: MIT -->
# Retain selected native HC after R416

Keep `build/q2-indexer-carry-normal-r406` as the selected normal bench/server
reference. The private R415 fixed-width HC candidate is numerically qualified
on this comparison, but does not improve complete model prefill.

The unchanged PP2048/chunk2048/TG128 C1 AR corpus-walk comparison covers
all 128 depths through 256K. Full-curve PP changes 1377.529 to 1376.384
tok/s (-0.0831%), with paired changes -0.0754/-0.0908%. Twenty-four cells
are positive and 104 negative; both pairs favor the candidate in 13 cells
and the control in 58. The positive 256K endpoint (+0.1435%) has one of
two favorable pairs. Retain every sample and positive cell for investigation;
do not infer a favorable context cutoff from this dataset.

Ordinary AR uses unchanged dispatch. Its aggregate -0.0426% movement is a
guard and does not establish a changed decode-kernel effect. The separately
traced HC operator improves at all three depths, while the 256K whole trace
gets slower. All unrelated signed kernel/overlap/gap terms remain in the
measured report. No cause for those movements is asserted.

Restore only the shared HC include and entry to the exact selected source.
The selected R406 bench, server and capture binaries remain hash-identical.
All 23 native HC function bodies, `.text`, `.rodata` and AMDGPU metadata/ABI
match the selected object. The rebuilt object's generated HIP compile ID
and debug/link tables differ. The initial whole-ELF equality check failed
and is retained; the subsequent check independently verifies all functions,
constants, resources and exports, normalizing only the identified compile ID.
All 13 focused CPU/sanitizer/composition tests pass; local peak is 95.25 C.

The fixed-width source, qualified component, R415 binaries, all favorable
cells and the complete model result remain retained. This is a negative
model-delivery decision, with no minimum-gain veto or precision reduction.
Broader HC/indexer, task quality, serving/concurrency and 2300 PP / 37 AR
remain open. MTP stays paused. No deployment or future GPU grant follows.

[All model measurements and signed ledgers](HC-MOE-ROUNDED-SUMS-MODEL256K.md).
[Decision and restored-source receipt](../../../../../development/validation/qwen-hc-moe-rounded-sums-model256k-delivery-2026-10-26.json).
