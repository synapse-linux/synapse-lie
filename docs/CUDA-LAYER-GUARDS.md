# Device fault propagation between decoder layers

The C17 submission APIs now accept an immutable device U32 from a preceding
stage. A nonzero value suppresses numerical reads and candidate writes through
DeltaNet, the attention input, and complete linear/attention decoder layers.
Dependencies stay on the borrowed CUDA stream, without a CPU wait between
layers. This is shared inference code, independent of HTTP.

## Contract

The new entry points are additive; existing argument structures and ABI 1 stay
unchanged. Ordinary calls remain available. Guard validation first checks every
ordinary operand, then requires an aligned, nonnull, four-byte device span
disjoint from every required canonical operand extent. Unused capacity is not
treated as an operand. A nonzero device value does not excuse invalid pointers,
shapes, ownership or control metadata.

| API | Propagation |
| --- | --- |
| `lie_cuda_qmm_guarded_enqueue` | Protects decode group-sum production as well as projection; the existing summed variant consumes producer sums |
| `lie_cuda_gdn_guard_enqueue` | Protects decode, chunk prefill, accepted-prefix replay and state/convolution tails |
| `lie_cuda_gdn_block_guard_enqueue[_summed]` | Protects both projections and recurrence; caller retains the upstream status |
| `lie_cuda_attn_prep_guard_enqueue` | Skips projected inputs, position and rotary reads; writes `LIE_ATTN_PREP_UPSTREAM` (16) |
| `lie_cuda_attn_block_guard_enqueue[_summed]` | Guards input/preparation; existing QSA/attention/gate statuses propagate the failure |
| `lie_cuda_linear_layer_guard_enqueue` | Guards both HCs, DeltaNet and MoE; final status is `LIE_LINEAR_UPSTREAM` (32) |
| `lie_cuda_attn_layer_guard_enqueue` | Guards the first HC/attention and its downstream chain; final status is `LIE_ATTN_LAYER_UPSTREAM` (16) |

Complete attention blocks/layers still require an initialized, valid control
position on failure: downstream status/plan kernels may inspect that frontier.
Standalone guarded preparation suppresses even the position read. Status resets,
invalid expert IDs, counts and other fault bookkeeping can be written while
numerical work is suppressed. Complete-layer upstream status takes precedence
over downstream bookkeeping bits.

Every guard producer must precede its consumers on the same stream, or through
an explicit completed dependency. Guards remain immutable until all consumers
finish. A later layer can borrow the preceding layer's status; scratch reuse
must not overwrite it while still in use. Captured graphs borrow the same spans
and shapes and do not extend their lifetime automatically.

Submission success is not device completion. Cancellation and partial enqueue
failure retain all buffers, weights and streams until drained. Successful
completion and zero status are necessary before using numerical candidates;
atomic publication of the model's accepted frontier remains the session owner's
responsibility. These guards detect/propagate modeled numerical failures, not
arbitrary physical GPU faults.

## Qualification

CPU fixtures validate guard extents/aliases and stop-on-first-enqueue-failure
ordering in both modes. Native Debug and ASan/UBSan run on ARM64 with leak
detection. The CUDA suite compares zero-guard arithmetic against the ordinary
path and checks nonzero suppression followed by recovery using the same graph.

The uninitialized-operand fixture chains linear status into attention on one
stream. Its 12 cases span PP/TG, 1/33 rows, 24/48 DeltaNet value heads,
BF16/int8 attention cache and all three rotary modes. Only the guard, valid
attention frontier and output sentinels are initialized; numerical inputs and
weights stay unread. It also exercises ordinary guarded projections, replay
prefixes zero/all and standalone preparation with an uninitialized position.
This fixture uses synthetic geometry, not original-weight inference.

Separate original-weight layer checks cover PP/TG, 1/33 rows, and dense/sparse
attention histories. Guard zero preserves the existing exact decomposed,
chunk and graph comparisons; nonzero preserves residual/PSS and state/cache
candidates. Linear weights use the shared C17 loading owner. Qmm and DeltaNet
regression suites retain their independent GPU numerical comparisons.

The [verification receipt](benchmarks/2026-10-02/dgx-layer-guards/verification.json)
records actual attempts, retained failures, sanitizer scopes, source/binary
identities and postflight. Numerical ports retain their existing TensorFold/MiaAI
MIT provenance; the added guard contract and composition are first-party code.

All 12 original layer cases, 12 uninitialized chain cases, 30 qmm and
20 DeltaNet cases pass. Native Debug/ASan suites pass 30/30. CUDA memcheck,
racecheck and initcheck pass the full primitive/fault-chain suites and original
33-row linear/attention PP/TG, with sparse attention history. Racecheck uses one
analysis worker except final attention prefill (two). The receipt retains 55
attempts: 52 pass, two corrected builds fail, and the first one-worker attention
prefill racecheck is deliberately interrupted before its successful two-worker
replacement. It also records all 111 owned identities absent at postflight.

Minimum sampled MemAvailable reaches 525959168 bytes during instrumented
DeltaNet racecheck with the reference loaded. The 8192 MiB admission estimate
is not a cap or reservation; these runs do not qualify full-model memory fit
or operating headroom.

## Reactive scope and remaining work

This removes a need to inspect each layer's status on the CPU before submitting
the next. It adds no inference thread and proves no throughput gain. Guarded
kernel variants and final candidate scans have costs to measure in the complete
model; a queued graph alone is not a demand-driven scheduler.

The shared model/session owner must still connect these components to device
completion, bounded PLE read-ahead, cancellation and atomic accepted-frontier
publication. The existing executor ABI 2 promises completed calls; an asynchronous
session boundary must explicitly distinguish submission from completion instead
of returning enqueued work as a completed executor outcome.
Full generation, sampling, MTP, vision, RAM/optional SSD state,
quality, long contexts and matched C1/concurrent performance remain required.
