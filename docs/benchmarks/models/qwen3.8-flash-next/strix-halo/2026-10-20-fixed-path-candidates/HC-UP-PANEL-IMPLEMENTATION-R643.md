<!-- SPDX-License-Identifier: MIT -->
# R643: private lossless HC-up panel implementation

The original-F16 packer and both private consumer kernels are implemented,
compiled and linked into a synthetic qualifier. No GPU workload has run for
this block; numerical parity, operator timings and model integration remain
open. Normal R627 stays selected, R641 remains the latest completed model
comparison and MTP optimization stays paused.

Follow-up: [R644 now completes the actual GPU fixture, operator timings,
whole-image checks and exact CPU replay](HC-UP-PANEL-COMPONENT-R644.md).
The statements here retain R643's earlier CPU/static scope. Model integration
and normal admission remain open.

## One delivery change over the actual native kernels

The R642 intake prices the reached `HcMixDeferredNormKernel` and
`HcQ8NormViewMix` at 86.037423 ms per PP2048 chunk, 5.780883% of native
prefill kernel time averaged over the full R641 context walk. This is the
complete two-kernel scope, not an estimate of weight-fetch time alone.

For original M10240/K320 F16 weights, the packer copies aligned 16-byte raw
packets into 256-row/K32 panels. It performs integer address arithmetic and
raw vector copies only. The actual shared canonical bodies supply both
private consumers through two reversible address edits each: weight base
and K32 stage stride. Canonical production sources are unchanged. Native
gate order, output tiling, low/high K16 F32 chains, LDS staging, barriers,
sigmoid, normalization, half publication and Q8 output quantizer remain.
The optional deferred injection kernel is retained in the complete consumer.

Original and mirror each occupy 6,553,600 bytes per matrix, co-resident in
both comparator arms. No model mirror allocation, actual tensor-count fit,
new precision conversion or production selector is introduced here.

## Checks actually executed

| Check | Actual result |
|---|---|
| C17 entry normal and ASan/UBSan/LSan CTests | Both pass: 409,600 independent vector coordinates, 42 valid dispatches and 2,997 no-enqueue consumer refusals each; pack refusal and launch-failure propagation also pass |
| Reversible composition CTest | Pass for both canonical bodies, including changed/missing/duplicate anchor refusals |
| Saved-result reader unit tests | Three pass: full raw-bit panel permutation and corruption, matched timing/order/warmup checks, fixed case/injection inventory |
| Actual gfx1151 HIP/C++20 compilation | Packer and both private numerical objects pass |
| Complete native function audit | All 50 native functions retain exact instruction bytes and ABI/resource metadata against the selected archive |
| Linked qualifier and masked build-info | Pass; all three exact expected complete images are embedded, five complete images total |
| Selected normal bench/server and retained model comparator | All three binary hashes unchanged |

| Private consumer | Native/private VGPR | Native/private LDS | Scratch | Static packets native/private |
|---|---:|---:|---:|---:|
| Deferred | 242 / 242 | 24576 / 24576 | 0 / 0 | 3817 / 3817 |
| Q8 norm view | 256 / 256 | 24576 / 24576 | 0 / 0 | 3701 / 3718 |

Static WMMA and barrier counts are equal in each native/private pair. These
facts establish preservation and compiler resources, not a speedup, occupancy
or physical bandwidth. The view variant adds 17 static instruction packets.

Five failed local build/check commands are preserved: a source-anchor space
mismatch, C++ list-initialization narrowing, two stricter warning-policy
failures in unchanged included native bodies, and fixture HIP include order.
The warnings are scoped explicitly; no native numerical source was edited to
silence them. The final captured-argument reader uses `memcpy` for pointer and
scalar decoding. The initial successful pre-reader-hardening binary receipt
also remains historical. No failure was a GPU execution.
An additional text-retention helper initially rejected Git's combined
diff/whitespace status3; its source and observed failure are retained. The
corrected reader keeps the original bytes through lossless wrappers.

## Prepared GPU test, not yet executed

The linked test is prepared to retain eight full raw-bit pack cases with
all 65,536 half bit patterns, eight aligned base offsets and independent
permutation checks. Its 35 numerical records cover 96, 127, 128, 129, 2047,
2048 and 2049 rows, asymmetric/zero/subnormal inputs, both consumers and
the optional injection. It captures changed-input graphs and complete
function/argument/dependency bindings, compares all output elements and
guards and retains 560 FP64 witnesses. These are planned counts, not results.

Timing separates resident consumers from preparation-plus-consumer calls;
three banks, both orders, warmups and every measured pair remain. Capturing
the packer in the latter scope charges its actual cost rather than treating
the mirror as free. Loaded-image checks require both combined native/private
consumer images and the packer image. The independent saved-array review,
owned retirement, strong closure, release, external scans and exact replay
must pass before evaluating performance or preparing a model caller.

- [x] Implement the raw GPU packer and private shared-body consumers.
- [x] Pass actual CPU/sanitizer, composition and reader tests.
- [x] Compile and audit full native preservation and private resources.
- [x] Link and bind the complete qualifier images; masked preflight passes.
- [x] R644 freezes and admits the bounded fixture with fresh live checks.
- [x] R644 executes/reviews full numerics, graphs, images and exact CPU replay.
- [x] R644 measures preparation and complete consumers, retaining all orders.
- [ ] If supported by the result, integrate the shared C17 model mirror owner
  and perform matched model qualification. No default is selected yet.

[Source, command, failure and binary receipt](../../../../../development/validation/qwen-hc-up-panel-implementation-r643-2026-10-31.json).
[Earlier coordinate/intake checkpoint](HC-DELIVERY-PANEL-INTAKE-R642.md).
