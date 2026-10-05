<!-- SPDX-License-Identifier: MIT -->
# Shared keyed read-ahead owner

The C17 core now owns exact-key futures independently of model, GPU backend,
HTTP and clients. This is the shared ownership layer needed for the original
TensorFold PLE pipeline. The original-cycle bench now binds model-wide PLE
tables, next-piece prediction and shared readiness to it. That integration is
HOST-qualified; a fresh actual-model GPU witness remains required. The earlier
C1 model witness qualifies its preceding source and remains separate evidence.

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
retains its checkpoint source hashes, nine exact original comparisons, actual
command exits, the sanitizer failure and31 raw log/metadata hashes.

## Model-wide pipeline integration

Original `multi._read_ahead` predicts the next prompt piece from the accepted
raw PLE history concatenated with the current piece, taking the last ngram-1
tokens. `forward.read_ahead` computes every eligible layer's exact IDs and
submits before current staging/compute. Original PLE futures belong to their
model tables, rather than to one HTTP request or one session.

`lie_qwen_ple_pipeline` owns sparse result/scratch pools and one future queue
per PLE table. It borrows the model/index, direct queue and common wake. Exact
keys and raw results persist across sessions and resident bench trials, subject
to the original depth2 eligibility policy. Session pinning and outstanding
consumer tickets refuse close before mutation; actual I/O retirement precedes
queue/buffer destruction. There is no eager loading of the n-gram tables.

The additive prompt-window capability supplies the actual following physical
prompt piece from the shared generator. Before current staging/compute, the
session derives its future history from accepted history plus current input,
computes existing per-layer IDs, and submits immutable copied keys. Ordinary
misses use the independent direct lane. Forecasting publishes no token/KV/PLE
history. Only the existing acceptance frontier updates that state; final
prompt and decode have no forecast piece. Cancellation retires current loans;
model-wide unused futures remain eligible until consumed, evicted or stopped.

Every direct/future queue publishes READY and worker retirement to a borrowed
common `lie_wake`. The outer reactor drains it before advancing all interested
generators. Individual consumers never drain it. WAIT_IO selects that FD, so
completion on either lane wakes the shared inference flow without a new
notification thread, periodic polling or an HTTP dependency.

For T PLE tables and W configured gather workers, the pipeline creates T future
queues with T×W explicit I/O workers, plus the existing W-worker direct queue.
Each worker has a planned 512 KiB stack. The model owner plans raw/scratch/key
storage and queue/stack bytes once; sessions charge their own pinned staging
and IDs while omitting duplicate gather scratch. Native fixed pools and shared
direct helpers differ from the original's lazy per-table gather pools plus
one future worker. This distinction and physical memory remain acceptance
gates. The native transfer currently copies a completed raw result into owned
session pinned staging; that extra copy and overlapping storage require review
before any one-to-one memory/dataflow or performance claim.

`--gdn-flow original` now selects this candidate in the CUDA bench. Plan JSON
reports `ple_flow`, future queue/worker counts, stacks, queue bytes and owned
HOST bytes. Shared physical source/staged bytes and reuse counters appear in
`ple_read_ahead`; these differ from per-session consumed-byte totals.

Seven focused CTests pass in each GCC Debug, Clang Release and GCC
ASan/UBSan/LeakSanitizer configuration:21 executions. Nine unchanged-original
ReadAhead/key comparisons and six exact `_read_ahead` method comparisons pass.
The latter compare actual generator current/next pieces and predictive history,
including EOS and the short final piece. Synthetic sparse table bytes match
an independent ordinary gather. A controlled future gate proves current
progress while the next read remains blocked; cancellation and a deferred
failed read preserve position7 and publish no output. Budget/physical pressure,
consumer pinning, shared wake publication/retirement and failed rollback are
also controlled. The device boundary is a lifetime stub, never CPU forward.

```sh
python3 -B tools/run-ple-pipeline-host.py --output evidence/ple-pipeline-host-fresh
python3 -B tools/run-ple-pipeline-host.py --san --output evidence/ple-pipeline-san-fresh
```

[Source-bound pipeline HOST receipt](benchmarks/2026-10-05/read-ahead/pipeline-host-qualified.json)
preserves command exits, preparation failures, exact original comparisons and
raw/source hashes. Leak detection remains enabled outside the previously
unsupported ptrace sandbox. No remote connection/build or GPU run occurs.
A fresh source-bound ARM64/SM121 build and original actual-model witness are
next. Whole-engine algorithm/memory/batching/performance parity remains open.
