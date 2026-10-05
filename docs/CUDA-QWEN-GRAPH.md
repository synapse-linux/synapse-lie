# C17 staged Qwen text graph

The additive [original multi graph](CUDA-QWEN-MULTI-GRAPH.md) now owns budgeted
pinned staging and separate DEVICE row/cache tables. Original-cycle sessions
select full-row multi decode; prefill keeps bounded windows. Begin repacks
current state loans, first step uploads exact prefixes before embedding and
retirement retains them through READY/failure drain. Seven focused HOST tests
pass in Debug/Release/ASanUBSanLSan. SDK linking and actual128K model comparison
remain open; no new numerical body or throughput qualification is introduced.

The [deferred-flow candidate](DGX-DEFERRED-FLOW.md) updates stage ordering to
the complete v0.6.1 reference: one mutable H, shared HC scratch, preceding MoE
folded at HC1, in-place PLE after pending writeback, and separate final stream
copy/readout. HEAD_NONE now runs the mixer and validates its selected candidate,
then seals without vocabulary projection or an output loan. Reserved arena
slack preserves the preceding admission plan. Seven Debug/seven sanitizer CPU
fixtures pass; current GPU/model/performance acceptance remains open.

Base-model MoE dispatch now follows complete v0.6.1 multi-decoder policy:
grouped expert arithmetic and BF16 pairs for decode too. Other operators keep
their own modes, and the planner sizes the corresponding validated buffers.
The [first-decode comparison](DGX-MOE-POLICY.md) is exact; full sampled-output
quality/performance gates remain open. This changes no public ABI layout,
reactive demand, completion ownership, thread count or host wait.

`lie_cuda_qwen_graph` composes embedding, PLE, complete linear/attention layers
and the final vocabulary head outside HTTP and client code. It owns a reusable
device workspace, pins the shared weight store, and borrows one active
[session-state transaction](CUDA-QWEN-STATE.md). Submission, completion, output
consumption and accepted-state publication remain separate operations.

This is first-party MIT C17 composition of the existing numerical ports. Stage
order and bindings follow the pinned TensorFold `qwen4_exp/cuda/forward.py` and
`state.py` at `191188075bca56a7c71074a79375eb4c1cb22e1c`. The existing
`third_party/TensorFold-LICENSE` and component provenance apply; this increment
imports no new numerical source or dependency. The graph is an ordered model
execution plan; whole-model CUDA Graph capture/replay is not implemented here.

## Workspace and ownership

The pure C17 planner uses a bound host catalogue, without CUDA calls or payload
reads. It calculates the maximum stage workspace over every layer and PLE
insertion in both PP/TG modes at `max_rows`, and the head at `logits_rows`.
`logits_rows=0` preserves the full-window capacity; explicit values from one
through `max_rows` bound simultaneous vocabulary rows. Two residual banks, final
producer partial sums, two status scalars and `[logits_rows, vocabulary]` BF16 logits
remain outside the shared working arena. The separate status banks prevent
scratch reuse from overwriting the preceding stage's immutable guard.

`device_bytes` is the aligned total. `residual_bytes` includes the residual,
partial-sum and status region; `logits_bytes` and `working_bytes` describe their
own regions. Additional 16-byte alignment between regions means these three
lengths need not sum to the total. Weights, session state, host I/O staging and
CUDA/allocator overhead are excluded. The generic head builder conservatively
reserves unused HC input/partial-sum scratch before aliasing the persistent
producer outputs. In the legacy planner and original prefill, attention windows
above 256 rows reuse a 256-row QSA score,
selection and attention-partial arena. QKV preparation, cache append, output
gating and both projections retain the full window. The planner includes the
two-word device position/fault control and the full attention output. This
follows the pinned reference's bounded attention workspace without adding a
host wait or changing accepted-state publication.

Creation requires every text weight group resident and ready. It checks the
workspace budget before allocating metadata/resources, pins the weight store,
prepares numerical launch settings and allocates one device arena. Partial
failure can return a poisoned handle for checked close. The creator thread and
current CUDA device own every operation. The graph creates no stream or thread;
all stages use the attached state's compute stream. Same-stream ordering permits
working storage to be reused after the previous stage's final consumer/check.

## Stages and transactions

`begin` attaches one matching ACTIVE ticket and takes an external state hold.
It validates geometry, capacity, KV representation and current row count,
without submitting GPU work. Mode 0 selects TG, mode 1 PP. Head modes are
ALL (0), LAST (1) and NONE (2). LAST projects only the final row; NONE is allowed
only for PP and skips the terminal head. Decoder layers process the whole window
in all modes. NONE still seals with the final decoder's propagated status.
ALL refuses an input window larger than its planned logits capacity before
borrowing/holding state or submitting work. LAST admits any decoder window with
one vocabulary row, and NONE uses no output rows. The session plans one logits
row for AR; direct graph callers can retain full or bounded multi-row heads.
Only text RoPE is admitted (`rope_axes=0`). Direct attachment checks geometry,
not checkpoint identity. The [shared session](CUDA-QWEN-SESSION.md) now creates
state and graph from the exact same store; portable checkpoint identity remains
separate work.

Each `step` submits one ordered stage without allocation or a GPU wait:

| Stage | Work and ownership |
| --- | --- |
| Embedding | Stage token embeddings into the first residual bank and initialize its status. |
| PLE | Yield a layer/ordinal/byte requirement until gathered rows are supplied; enqueue H2D, PLE and candidate-tail materialization. |
| Decoder | Construct the complete linear or attention descriptor and propagate the preceding device guard; read accepted recurrent state and write the other bank. |
| Head | ALL/LAST consume final residual/partial sums and project BF16 logits. NONE skips projection. Both paths seal with propagated status. |

PLE runs before its configured decoder layer. Successful submission returns
MORE, PLE or SEALED progress; `LIE_OK` never means completed inference. Numeric
fault guards suppress downstream numerical consumption/writes. Cache producers
must retain the state's append-prefix invariant. A cancelled ticket seals an
aborted outcome without submitting later stages.

Logits can be borrowed only after the state reaches READY with zero numerical
status, a completed head and no cancellation. A valid NONE window returns
`LIE_INVALID` from the
logits accessor without changing its output arguments; numerical failure and
cancellation retain their respective outcomes. Output transfers/consumers must
finish before `retire` releases the graph's state hold. Retirement does not
accept a candidate. The owner subsequently resolves the whole state window,
after all other holds are released. Discard leaves accepted banks/history and
prefix frontier unchanged; numerical failure alone does not poison a reusable
graph. The graph does not sample or publish tokens.

## PLE read-ahead and failure retirement

At a PLE stage, `step(NULL, 0, ...)` returns the exact raw triplet byte count
without submitting that stage. The caller may already have submitted a
[bounded sparse read](IO.md) derived from immutable token/history loans while
preceding GPU stages execute. Resume with the exact gathered layout in pinned
host memory. An incorrect size is rejected before the copy and may be corrected.

The caller owns the I/O ticket and host buffers. Keep the host input immutable
through device completion, including partial submission failure; a failed
completion requires checked draining before release. Hold state while I/O uses
its token/history loans. The graph neither cancels an external I/O job nor
releases its result. Temporary I/O completion and H2D consumption are distinct
lifetime boundaries.

CUDA/launch failures and failed weight-view borrowing poison the graph, which
must be retired rather than resumed. `abort` latches cancellation and seals an
aborted transaction after any submitted stages, including partial stage failure.
Normal retirement requires READY. If the attached state is FAILED, graph close
drains its borrowed stream before releasing the state hold. A failed drain,
free or unpin retains the handle and remaining resources. The graph never
destroys the borrowed stream or resets the device. All external I/O and output
consumers must be quiescent before close.

## Qualification

The [bounded-logits increment](benchmarks/2026-10-03/dgx-logits-memory/verification.json)
passes four focused native Debug/ASan tests, including 78 CPU graph cases,
12 capacity refusals and 31 failure boundaries. The GPU graph fixture runs
78 windows: 48 valid, 18 numerical faults and 12 cancellations. A one-row graph
agrees bitwise with full-storage last-row logits and candidate fingerprints for
PP/TG at rows1/7/33; compact state-only recovery also passes. Graph and session
memcheck/initcheck report zero errors. The original-model chunk2048 metadata
plan saves 1016622080 device bytes per AR session; original payload/runtime fit
are outside this qualification.

The [state-only increment](benchmarks/2026-10-03/dgx-prefill-state/verification.json)
passes six focused native Debug and ASan/UBSan CTests. The CPU graph owner now
covers **30 mode/geometry cases** and the same **31 failure boundaries**. The
real GPU graph has **63 windows**: 39 valid, 15 numerical faults and nine
cancellations. PP NONE/full-head candidate fingerprints match at 1/7/33 rows;
accepted state-only prefixes continue through exact TG recovery. Graph memcheck
and initcheck pass with zero errors and identical emitted records. The following
initial qualification retains its historical suite and racecheck scope.

On dedicated `.158`, **34/34 native Debug and ASan/UBSan CTests** pass with leak
detection. The graph fixture executes real C17 descriptor/alias validation with
a deferred CUDA stub: **24 combinations** of PP/TG, BF16/int8 KV, full/last-row
head and 1/17/33 rows. It injects **31 failure boundaries** across creation,
weight-view borrowing, stage submission, copies, sealing and retirement. These
are ownership/contract tests with no CPU numerical forward.

The real CUDA fixture loads a complete synthetic checkpoint: D512, vocabulary
129, one linear layer, one attention layer, two routed experts/top1 plus shared
expert, and one PLE before layer zero. State capacity is 64 with a 33-row window
and int8 KV. One real I/O worker serves sparse reads through the bounded queue,
with eventfd completion, pinned staging and explicit state/output holds.

Six PP/TG suites at 1/7/33 rows exercise **54 windows**: 36 successful forwards,
12 injected numerical faults and six cancellations. Repeated discard/recovery
has bitwise-identical logits and candidate-state fingerprints; the last-row
head equals the full head's last row. Failed/cancelled candidates preserve the
accepted prefix. Subsequent decode after acceptance, including PP-to-TG, also
recovers exactly after failure. Twelve windows are explicitly accepted. Valid
logits are finite and nonzero. The fixture synchronizes to inspect completion
and device bytes; it is not a production reactor implementation or an overlap
measurement.

Memcheck and initcheck cover all 54 windows with zero errors. Racecheck covers
the nine-window one-row suite in both PP and TG, with zero hazards/errors/
warnings and one analysis worker. These sanitizer runs use capsule
`3c2eed805bb4e62c`. Final capsule `ab07f714e2a68a90` adds graph poisoning on
failed weight borrowing and the corresponding CPU failure injections; Debug,
ASan and the full GPU fixture pass again. Numerical kernels and descriptor
wiring are unchanged between those capsules.

The [receipt](benchmarks/2026-10-03/dgx-graph/verification.json) verifies **22/22
native attempts**, three immutable source capsules and **96 collected files**.
At **2026-10-02 23:55:36.491524 UTC**, all 44 recorded owned identities are
absent and the same lease is free. The loaded reference identity and checkpoint
metadata/shard stats are unchanged. GPU/platform peaks are 48/62.3 C; minimum
sampled MemAvailable is 12710055936 bytes. ACPI is not per-core CPU telemetry;
admission estimates are not reservations/caps and coexistence with the reference
does not provide clean performance isolation.

## Remaining model and performance work

The subsequent [completion bridge](CUDA-COMPLETION.md) replaces the fixture's
initial graph-completion stream drain with pollable notice/watchdog FDs and
owner event observation. Later inspection-transfer drains remain. This advances
device notification without changing numerical kernels or state acceptance.

The complete GPU fixture uses synthetic weights and dense short-context
attention. No original whole-model forward, generated text, sparse/long-context
whole-graph result, BF16 whole-graph numerical qualification, model fit or
throughput result follows from it. Earlier original component and long-context
selector checks retain their own narrower scopes.

The [shared session owner](CUDA-QWEN-SESSION.md) now binds one exact weight
store, graph/state, bounded PLE reads and completion/readback. It advances the
graph without normal stream waits and accepts/discards whole windows. Its
synthetic GPU qualification includes 12 bitwise comparisons against direct
full-head graph execution. Next are tokenizer/sampling, portable checkpoint
identity and committed output through the production shared reactor/core. Executor
ABI 2 still promises completed calls; enqueue cannot satisfy that promise.
Native multi-sequence batching, MTP saved intermediates and accepted-prefix
replay, vision, RAM prefix reuse and optional SSD state persistence remain open.
Shared scratch currently overwrites intermediates that MTP replay may need;
those require separately budgeted preservation or qualified recomputation.
Small-row fused HC, tiled attention scratch, CUDA Graph replay and matched
C1/concurrent quality/context/performance measurements remain required.
