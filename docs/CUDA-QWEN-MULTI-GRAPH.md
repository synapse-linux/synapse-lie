<!-- SPDX-License-Identifier: MIT -->
# Original multi attention in the C17 model graph

The original-cycle session now selects an additive graph constructor that owns
the row/cache tables used by the [multi attention composition](CUDA-ATTN-MULTI.md).
It prepares current cache loans at each decode begin, queues their exact table
prefixes before embedding and retains every HOST/DEVICE description through
completion or checked failure drain. Model selection is implemented in source
and HOST-qualified. Its SM121 SDK build and actual-model GPU comparison remain
open; the preceding isolated numerical receipt does not qualify this integration.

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

No remote connection/build/run occurs here. The next source-bound SM121 SDK
link and complete 128K model/dispatch/intermediate witness must obtain a fresh
dedicated `.158` lease. PLE next-piece read-ahead, broader mixed batching,
dynamic cache growth, whole-model CUDA graph ownership, wider stage/shape
reviews and matched uninstrumented performance remain explicit gates.
MTP and vision remain separate fork work. This first-party MIT adapter reuses
the attributed shared table translation and numerical entries without changing
the frozen TensorFold source, numerical bodies or qualified artifacts.
