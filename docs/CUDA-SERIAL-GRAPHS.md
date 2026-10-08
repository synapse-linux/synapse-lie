<!-- SPDX-License-Identifier: MIT -->
# Serial CUDA graph cache — source WIP

The current source following `57c2bb25` selects the shared original runtime
context: private cached domains, separate capture queue, outer/context device
barriers, cache empty, original instantiate flags/keep_graph=False and final
warm synchronization. Main/MTP consumers restore their ordinary bindings after
capture, also on failure. Source is uncompiled/untested; historical differences
below are superseded by this wiring, with installed acceptance still deferred.
[Current context and private pool contract](CUDA-GRAPH-CONTEXT.md).

The subsequent unqualified source increment adds actual primitive serial MTP
dispatch and original both-parity/main/MTP graph warm. Full request, synthetic
prompt warm/reset and client adoption remain.
[Current MTP/warm contracts](CUDA-SERIAL-MTP-WARM.md).

The shared C17 serial owner now contains the original graph keys/buckets and
actual CUDA capture/instantiate/replay/destruction source. Main decode selects
the attached cache after exact staging. Private MTP compute supports the same
cache; complete serial MTP/request dispatch, original startup warm and client/
default selection still remain. All new/inherited serial source is uncompiled/
unrun. This is not graph SDK qualification, whole-engine1:1, original-weight
parity or performance evidence.

The independently retained, unchanged reference is TensorFold v0.6.1
17c73e189f5e6a5304cda7ea37f086f9c49b4788 with recipe patch
4c0dea8ebe93a1d445d6a716b5a38995ff6e9362, particularly original
`qwen4_exp/cuda/graphs.py`, `forward.py`, `mtp.py` and `decode.py`.
Vendor bytes and attributed numerical CUDA bodies are unchanged. Their original
licenses/notices remain authoritative; new first-party controller source is MIT.

## Keys, ABI and reservations

`cuda_qwen_serial_graphs.h` adds metadata bucket/plan and attachment/status APIs
without changing serial ABI1 option/window structs. Main keys are
`(rows,cur[0],context)`; MTP keys are `(rows,context)` with independent MTP
position. The original bucket is
`min(capacity,max(8192,next_power_of_two(position+rows)))`. The primary admits
`max(8,depth+1)` rows as the original Engine; twins have no graphs. Nonuniform
recurrent banks refuse the cur[0] key instead of replaying another bank's pointers.
Following `af7f12ef`, the enclosing engine metadata plan now uses that actual
resource maximum too. Its previous `depth+1` argument understated the table for
depth below seven. Explicit startup warm remains `depth+1`. The correction is
source only and leaves ABI layouts unchanged; checks remain postponed.

The complete possible HOST key table is charged before either allocation against
the existing whole-family envelope. Capacity262144/rows8 has six buckets, 96 main
entries and 48 optional MTP entries. Partial allocation/SDK failure retains the
owner and reservations through checked close. Opaque CUDA graph/exec SDK storage
is excluded; metadata counters do not establish actual physical memory fit.
Attachment creates no graph, numerical work, queue, event or worker. The final
wrapper still must attach for original graphs=True and honor graphs=False.

## Reactive compute and actual graph lifetime

Token/PLE/MTP staging stays outside capture. Main compute uses the same original
embed/layers/head with a bucket override for prep/score/select/attention; DEVICE
position advances dynamically, while physical State/cache and scratch retain
full capacity. HOST position/history and accepted-prefix commit are not captured.

A missing key first warms the exact compute shape. Main warming advances one
model layer per owner step; MTP submits its original single layer. The existing
completion bridge supplies one owned later generation to observe/retire warmup.
WAITING uses that existing wake, without another event/thread or busy wait.
Thread-local capture begins/ends inside one owner call, so reactor callbacks
cannot enter an open capture. It captures no stage, allocation, completion,
sampling or commit. Capture, instantiate and replay retain the original tensors
and use the borrowed stream. Cached replay adds no sampling HOST frontier.

After replay C17 publishes saved GDN-window eligibility, since CUDA graphs do
not repeat HOST bookkeeping. This is submission, not completed State arithmetic.
Original output/sampling retirement and accepted-prefix commit remain unchanged.

The earlier source used its compute queue and warmup completion without the
original context barriers/private pool. Current source now selects those
runtime operations, including the additional synchronization inside Torch's
context: two pre-barriers and the outer post-barrier per capture. Actual
SDK/capture/allocation/order/failure acceptance remains deferred before any
whole-path parity claim. Static native compute retains its existing arrays.

Output/status destinations cannot alias the owner/table/retained family storage.
Own warmup completion retires before teardown; another consumer's completion
refuses teardown. Uncertain/invalidated capture is ended/re-queried before queue
drain or destruction. Failed operations retain handles and reservations for retry.
After actual drain, executables are destroyed before graphs, controls, State,
buffers, model pins and allocator queue. No borrowed queue is destroyed.

## Remaining gates

Prepared metadata controls cover 36 table shapes and original context boundaries
through1M/INT32_MAX, with unchanged outputs on refusal. They are uncompiled/unrun
and do not exercise graph SDK lifetimes or model inference.

Complete dedicated MTP/prefill/kept-state/request/sampling/grammar adoption,
original both-parity/all-window/MTP graph warm and synthetic prefill/reset startup,
and real client/default selection. KV4 remains State/resource metadata only:
current attention/prep numerical contracts accept BF16 or KV8. The selected
recipe's BF16 baseline does not qualify other formats.

Then one grouped build with actual controller/capture/order/cancel/alias/partial-
failure controls, focused CTest and ASan/UBSan; installed original SDK/tokenizer/
LSE artifacts under fresh global admission/original leases; complete original-
weight State/logit/token/grammar/failure parity; matched repeated performance.
Terminal Bench remains last. No build/test/SDK/GPU/model-payload/performance run
occurred here. [Source receipt](benchmarks/2026-10-07/serial-graphs-source/verification.json).
