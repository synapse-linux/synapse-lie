<!-- SPDX-License-Identifier: MIT -->
# Original multi attention in the C17 model graph

The original-cycle session now selects an additive graph constructor that owns
the row/cache tables used by the [multi attention composition](CUDA-ATTN-MULTI.md).
It prepares current cache loans at each decode begin, queues their exact table
prefixes before embedding and retains every HOST/DEVICE description through
completion or checked failure drain. Model selection is implemented in source
and HOST-qualified. Its source-bound SM121 SDK build now passes 18 ARM64
Release/sanitizer CTests and links the bench without numerical recompilation.
Its actual C1/live-row0 model witness now passes at prompt131072/output256:
2090 complete fields and observed original numerical dispatch agree. Broader
algorithm, physical stride/memory/batching and performance parity remain open.
The isolated operator receipt and this model witness have separate scope.

## Planning and selection

`lie_cuda_qwen_graph_multi_plan` returns the existing graph size record plus
`pinned_bytes`; `multi_create` takes a separate pinned budget. Existing public
options/size layouts and legacy entry points retain their contracts. Both
budgets are checked before CUDA resource creation. Original-cycle session
planning includes table pinned storage and enlarged graph metadata in aggregate
pinned/HOST/device budgets. Its constructor selects this new graph together
with the original state/cycle owner. Legacy sessions retain their constructor.

One sequence belongs to each graph/state owner in this increment. The shared
generic table packer remains independent of model, CUDA, HTTP and client code.
The model adapter maps six fields per attention layer: K, V, K scales, V scales,
index keys and pooled keys. BF16 uses empty scale loans. Each used cache extent
must match the actual state layout exactly; no device pointer is read on CPU.
Bindings retain model-layer indexes and separate attention-layer ordinals.

For maximum rows R and attention layers L, pinned I32 storage is `(2R+2)*4`
bytes, followed at the next 16-byte boundary by `L*6*8` I64 pointer bytes.
Separate aligned DEVICE slices are reserved after the graph working arena.
Both allocations occur at graph creation; descriptors live in fixed metadata.
First step uploads only the current I32 prefix and complete I64 table prefix.

Original decode uses full-current-row QSA/attention scratch and the deferred
multi layer. Original prefill retains 256-row windows and its preceding path.
Decode HC profiles stay inactive; prompt preparation observations are not
counted as decode selections. The planner conservatively admits decode scratch
at maximum rows, alongside prompt workspace. This exceeds the preceding
bounded scratch plan for some shapes and does not establish original memory
parity, residency fit or throughput.

## Reactive ownership and failure

`begin` checks the ACTIVE ticket, matching model geometry/capacity/cache dtype
and current position before preparing tables from the borrowed state view.
Shared C17 packing supplies the original POS/SID/FIRST/count and layer/field
pointer order. There is no GPU operation at begin. Fixed metadata, pinned
staging, DEVICE tables and caches cannot be changed while the graph holds state.

The two async H2D copies use the existing borrowed compute stream before
embedding. Numerical consumers follow on the same stream, without an added
worker, stream, allocation or CPU wait in begin/step. Subsequent steps also
refuse an externally changed transaction position. Selected attention keeps
the preceding projection/gate, HC/MoE, deferred-branch and propagated-guard
contracts. Whole-window acceptance remains the state/session owner's operation.

Graph retirement refuses before state READY. Successful retirement releases
the hold and permits tables to be packed again from current loans, including
moved storage and different row counts. Partial upload/submission failure
retains staging and the entire arena. Close of an attached FAILED state drains
its stream before releasing the hold; a failed drain preserves all resources.
Pinned-free failure also retains the poisoned owner, arena and weight pin for
checked retirement. No discard/rollback or accepted frontier is introduced.

## HOST qualification and next gate

Seven focused CTests pass in GCC Debug, Clang Release and GCC
ASan/UBSan/LSan: graph owner, session owner, row tables, multi composition,
multi operator, attention layer and block. The graph fixture uses real C
contracts with explicit fake resident weights/state/runtime; it performs no
model arithmetic. Sixteen BF16/KV8 × prefill/decode × 1/33/257/513-row cases
cover two attention layers at capacity8192, current/moved cache loans, exact
queued prefixes and immutable staging. No enqueue completes a queued copy;
only explicit fixture completion drains them. Thirty-two multi failure
controls retain/release the correct pin, arena, hold and weight pin, including
copy2 refusal after copy1 and failed draining. Existing 78 graph cases,
12 capacity refusals and 54 session windows continue to pass.

GCC indentation and Clang unused-counter preparation failures remain intact
with exit2; the latter's seven Debug tests passed before the Release refusal.
Raw logs, all actual exit codes and candidate source hashes are retained in
the [immutable HOST receipt](benchmarks/2026-10-05/model-cycle/qwen-multi-graph-host-qualified.json),
SHA25681b051d87cb7c00b83e4152240c0b0459be85a128b6faf7e700156a74b46f4bc.
Reproduce with:

```sh
python3 -B tools/run-qwen-multi-graph-host.py --output evidence/qwen-multi-graph-host-fresh
python3 -B tools/run-qwen-multi-graph-host.py --san --output evidence/qwen-multi-graph-san-fresh
```

The HOST checkpoint above performs no remote connection/build/run. Its
subsequent source-bound SM121 SDK build is recorded below. Each complete 128K
model/dispatch/intermediate witness must obtain a fresh dedicated `.158` lease.
PLE next-piece read-ahead, broader mixed batching,
dynamic cache growth, whole-model CUDA graph ownership, wider stage/shape
reviews and matched uninstrumented performance remain explicit gates.
MTP and vision remain separate fork work. This first-party MIT adapter reuses
the attributed shared table translation and numerical entries without changing
the frozen TensorFold source, numerical bodies or qualified artifacts.

## Source-bound SM121 SDK build

Dedicated `.158` campaign `native-qwen-multi-graph-build-r1`, capsule
`0b02fb1d9c456160`, completes all three arms with exit0. Nine ARM64 Release
CTest controls and the same nine ASan/UBSan/LSan controls pass. The SDK delta
compiles nine C17 units, changes eight archives and preserves 74 other archives
byte-for-byte. Four new archive members provide the additive composition/table
owners. No numerical/CUDA unit is recompiled. The actual bench links those
archives with the existing SDK options and explicit static dependency group.

Compiled source manifest SHA256:
`dda2c13efd927c52eb1b594905e9754bf207acd56a56e9e169f3b47be2307f3f`.
Terminal result SHA256:
`97ae6cbffadefc2fda20dac137827045d190748adea5b926bbd3ce758e5a0f4e`.
Supervisor385626/start92235454 is absent and its SSH launcher is reaped0.
Fresh same-inode lease/source/artifact/reference STOP/configuration/free-GPU
postflight passes; 17 raw metadata/log files and 23 capsule sources are verified.
[Immutable SDK receipt](benchmarks/2026-10-05/model-cycle/qwen-multi-graph-build-qualified.json),
SHA256 `fc09328a538383ce8a367ecb0d043953fcf86b9846159b3b2344c78bf7eefd9b`.
These are build/ownership controls, not model inference or throughput evidence.

## Actual-model control and retained diagnostic failures

R1/capsule`d9dd12da553ea6cb` builds0 and the native 131072-token prompt arm
completes0 with all 256 output tokens. The original observer fails at its CUDA
capture entry and then its worker cannot reset state during capture. The
identity-checked controller receives SIGTERM via pidfd; its frozen runner
retires only its own container. Original arm/controller finish125, supervisor
is absent, launcher is reaped125 and all source/artifact/reference STOP/
configuration/free-GPU postflight checks pass. Terminal SHA256:
`d9513fb5273c4ab8f0683df38bfa2c8c0ca20bcff502515835cec2449dac8bf8`.
This does not qualify the new model selection or a full original comparison.

R2/capsule`a4163e6b6818742f` retains observer-build1/controller125 for duplicate
CUDA generated metadata inclusion (already included by `cupti.h`). It starts
no model arm, is retired with all postflight checks, and its actual launcher
exit125 is retained. Terminal SHA256:
`9623118b15fae28df9d888fa158a1d098eade09138bddf6a7118dd76da93db4e`.
[All source-bound failed controls and exact retirement evidence](benchmarks/2026-10-05/model-cycle/qwen-multi-graph-model-failures.json)
retain all actual arm/controller/launcher exits and raw metadata/log hashes.

R3/capsule`f5c6546452f00224` builds0 and passes four actual eager Triton trace
controls. Native model stops90 at its first traced multi entry because the
observer queries a launch handle as a CUfunction after the callback and gets
CUDA error400. Original is not admitted. Controller/launcher125 are retired
with all source/artifact/reference STOP/configuration/free-GPU checks intact.
Terminal SHA256:
`68f30e3834387be8ba47afeb32cd2f7b960187847327c4a474645abbee005d15`.
The corrected helper copies CUPTI's provided kernel symbol during its callback,
when that loan is valid; no handle reinterpretation or name inference occurs.

R4/capsule`b6398c4a2f9a80af` passes observer-build, all eager trace/runtime
controls and native128K/256-output model with exit0. Native checks all3060
DEVICE table entries and emits24 actual first/final-round launch traces. The
original observer exits1 on an incorrect assumption of score stride65536.
Frozen TensorFold's262144-token window has seven additional physical slots:
configured slots5/depth6 yield262151 cache slots and score stride65538.
The observer's later depth5/262150 assumption was also incorrect. No original
allocation is changed. Controller/launcher125 are retired with all postflight
checks intact. Terminal SHA256:
`8baa0d7fbb4a31673c808baed013ba503aa874686f600ad6f734f02da5fb6b0b`.
R5/capsule`4a14f656b54a5307` again passes build/trace/runtime/native model0
but original diagnostic1/controller125 for that incorrect depth5 check.
Supervisor493202/start92618725 is absent, launcher125 and all postflight
checks pass. Terminal SHA256:
`a464cfc704ed29e5912653cede9ea103be6018d46d34f36eddee0ff1e2277a11`.
R6 reads and verifies the actual original layout (including35 buffer rows).
Complete live-row0 fields agree; physical row-stride/reserved-slot/memory
parity remains unqualified, especially for subsequent batching reviews.

The corrected observer uses existing image CUPTI driver callbacks on the
actual calling thread and borrowed stream. It adds no capture, graph replay,
stream reassignment or duplicate numerical execution. Main/worker threads and
default/nondefault eager streams must pass four actual GPU controls before
either model arm is admitted. A separately sanitized native-runtime sampling
control then traces the existing SDK's real eager CUDA launches and verifies
its synthetic greedy output. It is not model inference. The native model
observer is also separately sanitized.
The unchanged original decoder and numerical binaries remain frozen.

The subsequently passed C1 model gate covers all preceding1944 complete fields plus144
multi Q/IQ/output/PO/PM/PL fields and two actual I32 row-table fields:2090
fields total, all256 whole-vocabulary logits/device samples/outputs and pending
metadata, all19200 prompt dispatch records, checks of current tables at all3060
decode-layer entries and24 actual first/final-round launch traces. Its six
numerical stages must have the original order/grid/block geometry. Explicit
LIE plan/status launches stay visible separately. These diagnostic executions
exclude performance timing and do not close batching/cache growth/read-ahead
or whole-engine gates.


## Qualified C1 selected-model witness

R6/capsule`a15a98ac0040ec92` finishes0/all five records. The unchanged original
runs at physical prompt131072/output256, requestedcontext262144, KV8/chunk2048,
IO16, temperature0/topK20/topP0.95/seed1234, concurrency1/noMTP. Its native
comparison reuses R5's actual completed model witness: identical C17 diagnostic
sources and compiled SDK, actual executable SHA256
`8fb9975c49d922789271334cc0d391aba7e9c9828ffb5a2e8134d36cf46e6254`,
and2353 retained witness file hashes. R6 verifies these before/after its
read-only witness mount; no native model rerun or new timing pair is claimed.
Its separately built, unused native observer binary remains recorded.

All2090 complete fields/2,829,270,416 bytes agree. Prior1944 values are
unchanged. All256 full-vocabulary logits, 8-byte device sample/status records,
output IDs and final pending metadata agree. Both paths verify actual DEVICE
row/pointer tables against current cache loans at all3060 attention entries.
The19200 complete prefill dispatch records match byte-for-byte. At first/final
decode rounds0/254 across12 attention layers,24 actual driver-launch traces
match the six numerical stages' order/grid/block geometry. Explicit native
`plan_multi` and status/bookkeeping launches stay separately visible; shared
allocation bytes and whole-engine scheduling equivalence are not inferred.

Original slots5/depth6 reserve seven physical slots: cache262151, QSA
stride65538 and35 buffer rows. Native uses cache262144/stride65536 and
conservative maximum-row decode scratch alongside prompt workspace. Exact
live-row0 agreement does not qualify those physical strides, memory or mixed
batching. Whole-path algorithm acceptance, read-ahead, wider shapes/stages,
cache growth, whole-model graph ownership and matched uninstrumented
performance remain open. The production shared-core backend/client selection
is not qualified by this C bench witness. MTP/vision are separate fork work.

Supervisor503767/start92689770 is absent, launcher reaped0 and same-inode
lease released. All source/artifact/reference STOP/configuration/free-GPU
postflight checks pass. Offline review independently verifies35 transported
R6 metadata files,33 R5 native metadata files,12 current capsule sources,
all field/sample hashes, two golden I32 tables and matched traces. Its first
local review exit1 (wrong metadata lookup for separately listed samples) is
retained; corrected review exits0 without changing any model evidence.

Terminal SHA256:
`e036836a4a56de8a9e6bae704e275621bd6236296cb7ed27ad4a82fce21095a2`.
[Qualified model receipt](benchmarks/2026-10-05/model-cycle/qwen-multi-graph-model-qualified.json),
SHA256`ab1be4eebdbcf799a82c87255f6a1270cb8528697f6845b2f18be5540441749c`.
[All complete fields](benchmarks/2026-10-05/model-cycle/qwen-multi-graph-model-fields.json),
SHA256`a68da8d0fe18ac45bd52d3e114b53660f9585cfe15306531eaa99c4c3a2f2018`.
[Matched numerical launch traces](benchmarks/2026-10-05/model-cycle/qwen-multi-graph-model-trace.json),
SHA256`3cb27e224198c1e2b46ca279828e497ca56acdad09eadd3daad63d2c68d5b86d`.
These diagnostic executions admit no new throughput or reactive speedup.
