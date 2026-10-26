<!-- SPDX-License-Identifier: MIT -->
# Indexer register-carry: shared automatic delivery preparation (R406)

The shared bench/server source now selects the already qualified carry instance
on optimized gfx1151, ordinary C1 AR PP2048, physical context 8K through 256K.
The C17 shape/capacity/phase selector and all numerical sources are unchanged.
This record proves source, CPU control flow and build composition. Actual
no-override model launches and the matched performance check remain pending;
R393 is still the selected qualified runtime.

The accepted input is [R403](INDEXER-CARRY-QUALIFIED256K.md), whose selected
125 contexts improve in both ABBA pairs. Its +0.563% aggregate PP belongs to
that private OFF/ON comparison, not to this newly linked normal artifact.

## Shared implementation

One existing source recipe supplies normal carry and the two private
comparisons. Normal gfx1151 has a compile-time default, without reading the
private indexer environment switch. Private builds retain explicit OFF/ON.
Compile guards remove unavailable HIP references on other targets even at
`-O0`; no optimizer elimination is required to link the native fallback.
The same C17 selector rejects unsupported context/shape/capacity, nonordinary
and captured requests. Existing session checks exclude MTP, speculation,
vision and steering. Accepted enqueue failure is returned without retrying a
second producer. There is no new allocation, synchronization, weight layout,
quantization or accumulation-order change.

The normal and diagnostic emitted executor/header are identical; their build
definitions differ. Compared with R402's actual executor, only the enabling
helper and compile guard around the existing enqueue site change. Normal
bench and server both contain direct calls from the attention owner into the
C17 selector and the same HIP entry. Their read-only data contains no private
indexer environment-switch name. This is static call evidence, not a launch.

## Verification

- 42 focused CPU executions pass; 21 use ASan/UBSan/LSan with leak detection.
- The actual emitted caller is compiled at `-O0` and exercised for normal,
  private carry, private pair and an unqualified target. All four environment
  settings (unset, 0, 1, invalid) preserve their intended policy.
- Context boundaries, all four scoring chunks, tails, nonordinary/captured
  requests, unsupported shape/capacity and accepted-failure propagation pass.
- Loader mocks exercise legacy, private and no-override wrappers. Missing
  required images fail; private overrides cannot masquerade as normal capture.
- Actual runtime CMake plans for gfx1150 and format-only builds include neither
  candidate object nor enabling definition. These are compile-plan checks;
  no full product or GPU qualification on gfx1150 is claimed.
- Incremental normal bench/server links reuse the retained qualified objects.
  Only the shared host executor is recompiled. Every other archive member and
  link input stays exact; all 35 GPU images match R402 byte-for-byte.
- Bench, server and the post-request capture wrapper pass masked preflights.

No whole clean rebuild or task-quality result is claimed. Original-F32
fidelity, broader serving/concurrency/cache cases and the 2300 PP / 37 AR
objective remain open. MTP optimization stays paused.

The initial CPU audit incorrectly expected gfx1100 to configure, while this
project supports gfx1150/gfx1151. Its exit1 and source are retained. The corrected
check uses gfx1150 and passes; gfx1100's rejection occurred before compilation.
The inherited `max_half_cols()` narrowing warning is unchanged and retained.

## Artifacts and remaining gate

Normal products are in `build/q2-indexer-carry-normal-r406/`. The immutable
comparison parent remains R402; the selected runtime remains R393. Fresh
model qualification must demonstrate automatic carry launches at eligible
depths, native fallback below8K/unsupported routes, loaded-image identity,
full output/counter checks and matched PP2048/TG128 measurements. No GPU
window was admitted during this preparation.

[Machine-readable receipt](../../../../../development/validation/qwen-indexer-carry-normal-preparation-2026-10-26.json).
