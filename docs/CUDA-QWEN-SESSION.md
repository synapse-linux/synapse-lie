# Shared C17 CUDA Qwen session

Original-cycle planning/construction now uses the additive
[multi graph](CUDA-QWEN-MULTI-GRAPH.md). Aggregate pinned/HOST/device budgets
include its table staging, fixed metadata and separate DEVICE slices; legacy
sessions retain their preceding constructor. The graph retains table loans
through the existing completion/drain boundary. Seven focused HOST fixtures
pass per Debug/Release/sanitizer configuration. Actual SDK/model GPU selection
and complete128K comparison remain unqualified by these CPU controls.

`lie_cuda_qwen_session` owns a complete text execution window outside HTTP or
client code. It combines the [staged graph](CUDA-QWEN-GRAPH.md),
[candidate state](CUDA-QWEN-STATE.md), [bounded sparse I/O](IO.md) and
[device completion bridge](CUDA-COMPLETION.md). The creator advances bounded
stages, waits through borrowed FDs and explicitly accepts or discards a completed
window. Successful output is an immutable pinned BF16 last-row vocabulary loan, or a
[device-sampled token](CUDA-SAMPLING.md) configured by the shared generator.
The [shared generator](GENERATION.md) now consumes that row through a C17
execution binding, accepts input and publishes native token frames under demand.
Production worker/HTTP dispatch remains separate integration work.

This is first-party MIT C17 composition of existing components, with no new
numerical source or dependency. The numerical ports retain TensorFold pin
`191188075bca56a7c71074a79375eb4c1cb22e1c`, their component provenance and
`third_party/TensorFold-LICENSE`; the recipe pin/notices remain unchanged.

## Ownership and budgets

A session borrows one exact resident text-weight store and one shared I/O queue.
It pins the store explicitly and creates its graph against the same store; the
graph has its own pin. State is constructed from that store's immutable catalogue
and cannot be replaced by an externally attached state handle. This establishes
in-process model/state binding. It does not establish portable checkpoint
identity or compatibility of persisted prefix states.

The session owns one graph/workspace, state/stream, completion bridge, host arena
and pinned arena. The shared store, catalogue/index and I/O queue must outlive
every session, including partial-creation and poisoned handles. All session
operations belong to the creator thread and current CUDA device. The queue must
have the same creator. A session never closes the shared queue or store.

Metadata-only planning performs no CUDA calls or model payload reads:

| Size | Requested storage included |
| --- | --- |
| `device_bytes` | Graph workspace, state arena and fixed sampling scratch/result. |
| `pinned_bytes` | State token/control staging, session logits/raw PLE gather staging and original multi graph tables when selected. |
| `host_bytes` | Session arena, graph/state metadata and completion metadata, including its wake owner. |
| `own_host_bytes` | Session metadata, per-PLE row IDs and gather scratch. |
| `own_pinned_bytes` | One BF16 vocabulary row, sampled result and maximum-window raw PLE gather buffers. |

Each PLE uses its bound n-gram head count, including all n-gram orders; this is
not necessarily the configuration's `ngram_heads` field. Alignment and overflow
checks precede allocation. Shared weights, I/O queue/worker stack, external
consumers and CUDA/OS/allocator overhead are outside these session totals.
Creation checks all three budgets before owned allocation. Original multi graph
planning admits full-maximum-row decode scratch; prefill and the legacy graph
retain 256-row QSA/attention windows. Head scratch and device logits are planned
for one row because every logits-producing AR window requests only its last row.
The independent graph API retains full/bounded multi-row head support. Each
concurrent session currently owns separate scratch
and a stream; there is no shared workspace pool or native GPU batching here.

## Window lifecycle

`begin` accepts copied physical token IDs and DECODE, PREFILL or PREFILL_STATE
mode. It checks input range,
remaining capacity, monotonic ticket space and enough free queue slots for every
PLE before mutating state. A later submission failure can retain live work and
poisons the session; it is not an admission refusal or an automatic retry.

The state transaction copies the tokens. The session attaches the graph with
head LAST for DECODE/PREFILL or NONE for PREFILL_STATE, takes an additional I/O
hold, derives PLE IDs from the accepted raw
history and new tokens, and submits all sparse reads before the first GPU graph
stage. This permits reads to overlap earlier stages and other sessions. It is
current-window read-ahead; the next-chunk pipeline from the reference recipe
is not implemented by this owner.

| Phase | Meaning and next action |
| --- | --- |
| `IDLE` | No active window; admit `begin` or close. |
| `RUNNABLE` | Advance one graph stage or resume a completed PLE input. |
| `WAIT_IO` | Wait for this window's required sparse input or final I/O retirement. |
| `WAIT_GPU` | Poll notice/watchdog FDs, then observe the recorded completion event. |
| `READY` | GPU and I/O consumers have finished; inspect outcome and resolve. |
| `FAILED` | Retained poisoned owner; checked close may still wait for I/O or drain GPU work. |

`advance` takes only this session's I/O tickets through `lie_io_take_ticket`.
Other sessions' completed results remain untouched. Successful results stay
borrowed while the graph uses their pinned staging. A PLE graph requirement
waits for its own read, then enqueues H2D and numerical work on the state stream.
One advance submits at most one graph stage or performs one completion
transition. The normal path allocates nothing and waits for neither GPU nor I/O;
the bounded queue still uses a short mutex.

After the graph seals state, the first completion stage establishes GPU status
readiness. The owner polls state and checks its numerical outcome. Only a valid,
uncancelled DECODE or PREFILL window enqueues either last-row logits D2H or
device sampling followed by its eight-byte result D2H into pinned memory. A
second completion stage establishes host-result readiness and validates the
sampling status before exposing a loan.
PREFILL_STATE skips the vocabulary head, readback and second completion stage;
it retains first-stage device/numerical validation. The owner also waits
for any outstanding sparse reads, releases its I/O loans/hold, and enters READY.
For logits-producing windows, the two stages and full-vocabulary readback have
unmeasured original-model latency cost.

`logits` returns a loan only for READY with `outcome == LIE_OK` and a
logits-producing mode. Successful PREFILL_STATE returns `LIE_INVALID` without
changing output arguments; failed/cancelled windows retain their outcome. The caller must
finish consuming it before `resolve`. `resolve(1)` retires the graph and accepts
the entire input window; `resolve(0)` discards it. Accepted position counts
absorbed input tokens. A token subsequently sampled from the head is not yet
absorbed into model state, emitted to a client or committed to `lie_flow`.
The current interface has no partial-window MTP acceptance.

## Reactor and cancellation

One owner can drive several sessions using one I/O worker:

1. Drain the shared I/O notification FD once, **before** inspecting sessions.
2. Advance every interested session; retain RUNNABLE sessions for another
   scheduling turn. One session must not consume another's result or own the
   shared notification drain.
3. When nothing is runnable, poll shared I/O plus the completion notice/watchdog
   FDs of **WAIT_GPU sessions only**. Those are `session_fd(s, 0)` and
   `session_fd(s, 1)`; the shared queue FD comes from `lie_io_fd`.
4. Apply fairness, output credits and request cancellation in the shared caller.
   This component provides readiness, not the production core dispatcher.

Do not continue polling retired completion FDs in READY or WAIT_IO: a trailing
callback notice may remain readable after event retirement. Only a current
event observation proves GPU completion; the watchdog requests observation and
does not release resources or imply a timeout. Final close drains callbacks
before freeing their storage.

Cancellation is a creator-owned latch. Before sealing it aborts the graph;
after submission it waits for GPU/readback completion. Queued reads can skip
execution; running reads may finish. No cancelled logits can be borrowed or
accepted. Numerical failure may be discarded and the healthy session reused.
I/O/CUDA failures poison it, preserve the actual error and require retirement.

Close admits only IDLE or FAILED. For failed partial dispatch it cancels and
claims its own I/O results; while any remain active it returns `LIE_INVALID`
with the handle retained. Once reads finish, it drains submitted GPU work,
releases loans and retires completion, graph, state, pinned storage and weight
pins in order. A release failure retains remaining resources for checked retry.
Initialization and close may synchronize; normal windows do not. A sticky GPU
failure can prevent safe retirement; there is no context reset or recovery
guarantee. No session/inference/completion thread is added. CUDA's internal
callback threads are distinct from the one LIE shared I/O worker.

## Qualification

The [bounded-logits increment](benchmarks/2026-10-03/dgx-logits-memory/verification.json)
reruns the 54-window session fixture and its 12 full-head graph controls with
one-row graph storage. Device planning is checked against state plus the compact
graph. Four focused Debug/ASan CTests and GPU graph/session memcheck/initcheck
pass. All final-row logits and generated IDs retain their reference equality.

The [state-only increment](benchmarks/2026-10-03/dgx-prefill-state/verification.json)
passes six focused native Debug and ASan/UBSan CTests and a real GPU session
fixture with **54 managed windows** and the existing 12 direct-graph controls.
Seven added windows cover state-only discard/cancellation/acceptance, refused
logits loans and bitwise-equal next-decode logits against a full-head prefix.
Deferred stubs additionally verify zero head/readback calls and one completion
arm for a successful state-only window. The increment's CUDA sanitizers cover
the graph and generation fixtures; the session-specific sanitizer results below
retain their initial 47-window scope.

On dedicated `.158`, **36/36 native Debug and ASan/UBSan CTests** pass with leak
detection. The new owner test compiles the actual session, planning, sparse
gather and bounded I/O against deferred CUDA/state/graph/completion stubs. It
injects **26 runtime failure boundaries**, including partial creation, dispatch,
holds, readback, acceptance and retained close failures. Resource counters return
to zero. Stub logits are visibly constant; this is not CPU numerical inference.
Named-ticket I/O tests also cover reverse result consumption, queue pressure,
wrong-owner access and stale/borrowed ticket rejection.

The real GPU fixture has D512, vocabulary129, one linear and one attention layer,
HC1, two routed experts/top1 plus shared, width32, PLE at layer0 with two actual
n-gram heads, capacity64/max_rows33 and int8 KV. Six suites cover PP/TG at
1/7/33 rows, discard/repeat, cancellation before dispatch and after head
submission, recovery acceptance, and subsequent one-token decode. **12 direct
graph/state controls** compare full-head final rows bitwise against the session's
single-row head and asynchronous host readback.

The fixture runs **47 managed windows**: 33 successful, 13 cancelled and one
injected sparse-read error. It emits 42 window JSON records; four interleaved
windows and the read-error window use assertions/footer evidence. Two sessions
share one two-slot queue, consume results in reverse order and cancel
independently; a third is refused before mutation under queue pressure. The
injected `pread` EIO forbids acceptance, preserves the accepted position and
leaves the shared queue/store alive after session retirement.

CUDA **memcheck and initcheck pass with zero errors**, covering the same 47
managed windows and 12 direct controls. All 42 emitted records agree across
ordinary and sanitizer runs. No numerical kernel changes in this increment;
earlier component racecheck results retain their separate scope.

The [receipt](benchmarks/2026-10-03/dgx-session/verification.json) verifies
**11/11 native attempts**, two immutable 282-file capsules and **50 collected
files**. Production code is identical between capsules. Only the GPU-only direct
control's n-gram head count changes before its first GPU run; the CPU-compiled
fixture is unchanged. At **2026-10-03 01:13:49.716328386 UTC**, all 22 recorded
owned identities are absent and the same lease is free. Reference identity and
checkpoint metadata/shard stats are unchanged. GPU/platform peaks are 46/60.8 C;
minimum sampled MemAvailable is 12809105408 bytes. ACPI, admission estimates and
coexistence with the loaded reference retain their telemetry/resource/performance
limitations. This campaign reads no original model payload.

## Remaining integration and performance

The [keyed sampler](SAMPLING.md) is now independently qualified against the
reference host rule. Next are tokenizer/chat formatting and the shared model/core
dispatcher connecting it to cancellation and output-credit ownership through committed
publication. Executor ABI 2 continues to promise completed operations; session
submission does not meet that promise or advertise a complete CUDA provider.

Original full-model generation, MTP state replay/draft execution, vision,
portable prefix identity, CUDA RAM reuse and optional default-off SSD state
persistence remain required. Whole-model long-context/quality and matched
C1/concurrent performance are unqualified. Independent streams and readiness
tests establish neither native batching nor faster inference. Next-chunk PLE
read-ahead, tiled attention scratch, fused small-row HC, CUDA Graph capture and
the cost of host logits/completion/dispatch require separate measurements.
