<!-- SPDX-License-Identifier: MIT -->
# Full mask-union counter fixture preparation — R424

The synthetic counter fixture compiles and its independent complete-array
reader passes CPU method checks. No GPU counter has executed, no original
model hook is implemented and no attention variant/default changes.
The active R421 model comparison is unchanged.

The compiled fixture declares 35 complete records: thirty short/tail row
cases across8K/32K/256K, two full2048-row cases, and three changed-input
replays of one captured counter graph. Inputs use deterministic empty, full,
correlated and xorshift32 recipes. Saved records retain full input before/
after arrays, all seven counters per quad, an independent C++ bit-at-a-time
witness, output guards and a bounded little-endian inventory/trailer. A
failing numerical record is saved before failure is reported. Resource
closure errors change the fixture exit code; no performance is measured.

The independent Python oracle represents each entire mask row as one large
integer and applies unions/tails/visibility as bitsets. It neither imports
the GPU word helper nor uses the saved C++ answer as truth. Three CPU toy
records agree with a separate bit-by-bit oracle. Twenty-five altered-header,
input, count/witness, guard, truncation, trailer and inventory controls fail.
The full35-record hardware inventory cannot be replaced by those toy cases.
These method checks are not actual device/module/graph evidence.

The qualifier contains the exact R423 compiled counter image and no other
GPU module. Its masked build-info passes; C17/HIP C++20 source and all original
R423 primitive sources remain bound. Build/test CPU peak is
88.250 C under98 C. One focused CTest and the
standalone CPU oracle check pass. No remote build/install or model access.

Before GPU qualification, freeze an independent run reviewer for the actual
exit, complete graph arguments/geometry, loaded-module bytes and full archive.
Actual counters/guards/immutability, changed-input graph execution, loaded
HSA capture, all hashes and unchanged CPU replay remain unverified. The
original-model diagnostic hook is separate pending work. A new bounded
window can be prepared only after R421 closes and its delivery decision is
made; this preparation is not admission or a future grant. Synchronized mask
diagnostics must never supply model throughput numbers.

No additional narrowing/quantization, production linkage, MTP resumption or
new attention implementation. All21 frozen R421 runtime sources stay exact.

[Private counter primitive](ATTENTION-MASK-UNION-PREPARATION.md).
[Source, compiled image and pending gates](../../../../../development/validation/qwen-attention-union-qualifier-preparation-2026-10-26.json).
