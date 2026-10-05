<!-- SPDX-License-Identifier: MIT -->
# Shared keyed read-ahead owner

The C17 core now owns exact-key futures independently of model, GPU backend,
HTTP and clients. This is the shared ownership layer needed for the original
TensorFold PLE pipeline. It is HOST-qualified; the selected model session does
not yet use it. The earlier C1 model witness remains separate evidence.

## Original algorithm

The frozen post-recipe source at TensorFold
`17c73e189f5e6a5304cda7ea37f086f9c49b4788`, recipe
`4c0dea8ebe93a1d445d6a716b5a38995ff6e9362`, supplies the reference:

| Operation | Original behavior | Shared C contract |
| --- | --- | --- |
| Key | Contiguous flattened I64 bytes | Exact byte/length comparison; model adapter supplies those bytes |
| Anticipate | Submit only a previously absent key | Duplicate leaves the existing future and insertion order intact |
| Depth | Keep latest two inserted keys | Configured depth2 for original PLE |
| Evict | Remove oldest eligible key, leaving its work running | Detach eligibility; retain key/output/scratch until actual I/O completion |
| Gather hit | Pop future once and take its result | Exclusive monotonic consumer ticket, even before read completion |
| Gather miss | Ordinary table gather | Same reader on the ordinary caller-owned I/O lane |
| Overlap | Background future and direct gather can progress independently | Split future/direct queues; no wait for an unrelated future |

The core copies byte keys into planned aligned storage. It creates no thread
and allocates nothing during prefetch, gather, collection or release. Its reader
uses existing fixed I/O workers and optional helper pools. Reader/context,
per-slot outputs/scratch and both queues must outlive the owner. Model adapters
retain their weight/index and GPU consumers under their own existing contracts.

This cache holds sparse row-gather futures. It does not change KV state, prefix
reuse, SSD options, accepted token history or any numerical operation.

## Admission and lifetime

Logical depth and physical slots differ. Slots exceed depth so a replacement
can be submitted before eviction. Running detached jobs and consuming loans
still occupy slots. Fixed buffer/queue pressure returns accepted0 without
evicting a key or issuing a consumer ticket. Only a successfully submitted
future can replace the oldest eligible entry. This bounded policy must be
included explicitly in the model's admission review.

The creator polls only named tickets and never drains a shared notification
inside the owner. The reactor drains both distinct queue FDs before inspecting
interested owners. A matching future's actual failure stays with its key until
consumption; a detached failure is retired without poisoning unrelated reads.

Observe permits payload use only for READY, statusOK and cancelled0. Release
requires explicit proof that every consumer, including async H2D, has finished.
Cancellation cannot reclaim a running buffer. Ordinary eviction never cancels.
Stop removes cache eligibility and cooperatively cancels queued/running reads;
existing consumer tickets still require explicit release. Close refuses any
consumer loan before mutation, otherwise stops/collects and retains its handle
while real I/O remains. It introduces no blocking wait or inference retry.

Snapshots expose storage/key bounds, logical cached entries, pending/ready
slots, consumers, retiring jobs, stopping/failure and submission/hit/miss/
duplicate/eviction counts. These are ownership counts, not throughput metrics.
Existing execution/session/model/status layouts remain unchanged.

## HOST qualification

Two focused CTests pass in each GCC Debug, Clang Release and GCC
ASan/UBSan/LSan configuration: six test executions. They use real asynchronous
I/O with synthetic readers and prove exact immutable keys, pop-once hits,
oldest eviction without cancellation, unreclaimed running work, concurrent
consumer buffer separation, queue pressure, ticket/owner refusals, deferred
reader failures, cancellation and eventual cleanup. A blocked future/direct
test proves an ordinary miss completes before the unrelated future is released.
Two owners also share a queue with independent output buffers.

The diagnostic executes unchanged `ReadAhead` and `_key` AST bodies from the
frozen post-recipe file. Its only table is an explicitly synthetic byte reader;
Torch/CUDA/model modules are not imported. Three cases compare complete reader
call keys and outputs for eviction, flattened key/pop-once reuse and independent
future/direct progress. All three match in all three configurations: nine
original comparisons. All original/source identities are verified before/after.

The first sanitizer attempt retains CTest exit8: LeakSanitizer refuses the
sandbox ptrace environment. The identical sources pass outside that sandbox
with `detect_leaks=1`, ASan and UBSan still enabled. This is an environment
failure, not a suppressed sanitizer or a model/GPU result. Preliminary
single-lane Debug controls also remain retained with their original exit0.

Reproduce in fresh persistent evidence directories:

```sh
python3 -B tools/run-read-ahead-host.py --output evidence/read-ahead-host-fresh
python3 -B tools/run-read-ahead-host.py --san --output evidence/read-ahead-san-fresh
```

[Source-bound HOST receipt](benchmarks/2026-10-05/read-ahead/host-qualified.json),
SHA256`238da18b690d3b6cf36d7aad98b3da397f8357464e746c15b81a4878e3f7f274`,
retains all current source hashes, nine exact original comparisons, actual
command exits, the sanitizer failure and31 raw log/metadata hashes.

## Model integration gate

Original `multi._read_ahead` predicts the next prompt piece from the accepted
raw PLE history concatenated with the current piece, taking the last ngram-1
tokens. `forward.read_ahead` computes every eligible layer's exact IDs and
submits before current staging/compute. Original PLE futures belong to their
model tables, rather than to one HTTP request or one session.

The remaining integration must bind shared per-table readers/buffers and
future/direct lanes, plan their real thread/storage budgets, provide current
and next physical prompt pieces through shared generation/session contracts,
derive exact predictive history including EOS and observe both readiness
sources. It must preserve speculative/discard/failure ownership without
publishing history early. The current source creates a shared building block;
it does not yet establish that complete inference flow, a GPU speedup or
whole-engine algorithm/memory/batching/performance parity. A new source-bound
ARM64/SM121 build and original actual-model witness are required after wiring.
