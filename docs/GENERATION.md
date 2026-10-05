# Shared C17 asynchronous generation

`lie_generator` connects physical prompt IDs, asynchronous execution,
[position-keyed sampling](SAMPLING.md) and bounded [output demand](REACTIVE.md).
It contains no HTTP, model-family or CUDA types. `lie_cuda_qwen_execution`
binds the [owned Qwen session](CUDA-QWEN-SESSION.md) to that contract. Both are
first-party MIT C17 composition; existing numerical ports and sampling helpers
retain their recorded TensorFold/NumPy notices. [CUDA sampling](CUDA-SAMPLING.md) now replaces the full host-row transfer for
supported settings; the portable host rule remains available.

The libraries are available to shared-core clients. The existing threaded
`lie_core` worker and HTTP server still use the completed-call Gufo executor;
linking `lie_generation` does not redirect those jobs to CUDA. The original-model AR smoke now passes; broader quality/performance qualification
and the production client/provider binding remain required.

## Ownership and execution

The additive `lie_execution_prompt_window` ABI1 supplies the actual next
physical prompt piece through `lie_generator_create_window`; final prompt and
decode supply an empty next piece. The copied capability must refer to the
same execution context and a borrowed common I/O wake. Its provider copies
immutable keys before return and preserves existing credit/ticket/acceptance
semantics. `lie_generator_read_wake` exposes the common notice; WAIT_IO uses
that FD. Drain each distinct common wake before advancing all interested
generators. Legacy providers retain their existing individual shared-queue FD.
The original-cycle Qwen bench uses this binding for model-wide PLE forecasts.
[HOST scope and remaining GPU/dataflow gates](READ-AHEAD.md).

`lie_execution` ABI 3 is an internal asynchronous contract, separate from
executor ABI 2's completed-call guarantee. Its copied descriptor borrows one
context and optional shared I/O queue. All callbacks and generator operations
belong to the creator/device owner. Snapshots are owner-side state, not a
cross-thread job publication interface.

Creation requires an idle zero-position execution context and an empty ACTIVE
flow whose chunk can hold `lie_generator_token`. Existing demand is allowed.
It validates physical IDs, at most 16 stop IDs, vocabulary and
`prompt_tokens + max_tokens <= capacity`. It copies prompt/options and budgets
generator metadata, prompt storage and sampler workspace before allocation.
The execution, shared queue and flow remain borrowed. Flow storage, session
storage, weights, allocator/runtime overhead and the fixed CUDA binding metadata
are separate budgets; `lie_cuda_qwen_execution_storage()` reports the latter.

Each `advance` performs one dispatch, completion or postprocessing transition:

| Phase | Owner action |
| --- | --- |
| `WAIT_CREDIT` | Wait for output demand and a free flow slot. No execution begins. |
| `RUNNABLE` | Advance again without blocking on a device/I/O event. |
| `WAIT_IO` | Wait for shared queue progress; drain each unique queue before advancing all interested generators. |
| `WAIT_DEVICE` | Poll the borrowed device notice/watchdog descriptors. |
| `RETAINED` | Cleanup failed; preserve resources and retry retirement, never inference. |
| `DONE` | No active window/reservation; the generator may be closed. |

`advance` drains only its flow's WORK_READY notice. The output consumer drains
OUTPUT_READY and releases borrowed frames. `lie_generator_fd` exposes these
dependencies without transferring FD ownership. The controller creates no
thread and allocates nothing per step. The CUDA session still owns one stream
and workspace per request, while one bounded I/O worker may serve many sessions.

`begin` copies the input window and returns a nonzero monotonic ticket. A
temporary queue-pressure refusal returns `accepted=0` without mutation or a
borrow. Errors can retain partial work: `retire` must establish quiescence
before reservations or buffers are released. The CUDA binding closes its failed
session through the existing checked retirement rules; its wrapper remains
alive until explicitly closed after the generator.

## Demand, frontiers and cancellation

One output reservation covers all chunks needed for the next logical output.
The first reservation spans the entire prompt prefill. Intermediate prompt
chunks request `LIE_EXECUTION_PREFILL_STATE` and accept completed input without
sampling or requiring logits. The CUDA provider skips the vocabulary head,
logits readback and second completion stage, while preserving decoder numerical
validation and retirement. Other providers may still compute an unused head.
`keep_prefill_logits=1` requests the previous head-per-chunk path for comparison;
its default is zero. The final prompt chunk and
subsequent decode windows consume either completed full-vocabulary BF16/F32
logits or an explicitly configured device-sampled TOKEN loan,
then accept input and publish a native C token frame through `lie_flow`.

`position` counts absorbed input. The newly selected/published token is
`pending_token`, to be consumed by the next forward. For a seven-token prompt
and three generated outputs, output frame positions are 7, 8 and 9; the final
output remains pending input. `ordinal` starts at zero. These frames are value
copies, not UTF-8 or network payloads; client token decoding/rendering is separate.

Stop IDs produce no output frame and finish the flow. `sampled_tokens` includes
stop candidates and candidates suppressed by a cancellation that arrives after
input acceptance. `output_tokens` counts only successfully published frames.
Borrowed/queued output prevents further dispatch when the flow has no free slot,
even if additional demand exists.

External cancellation uses `lie_flow_cancel`. Active work is cancelled and
retired with its reservation retained; late results are discarded. Cancellation
that wins after input acceptance but before publication suppresses output but
cannot undo that accepted input. A cancelled request must not subsequently
publish/cache that prefix. A provider's own CANCELLED result also terminates the
flow as cancelled. Backend errors remain errors and are not hidden by cancellation.
Closing a generator never closes its borrowed flow, execution or shared queue.

## Qualification and remaining work

The CPU fixture uses deferred synthetic execution and fixed logits, with no CPU
model forward. It covers chunking, absent demand, held-output pressure, F32/BF16,
stop/length, wrong-owner calls, allocation/budget refusal, cancellation before
dispatch and around completion/acceptance/publication, and ten failure/retirement
boundaries. The CUDA composition fixture also builds against deferred runtime
stubs to check ownership under ASan/UBSan.

The initial real GPU fixture uses a synthetic two-layer checkpoint: D512, vocabulary129,
one linear plus one attention layer, HC1, two routed experts/top1 plus shared,
PLE with two actual n-gram heads, int8 KV, capacity64 and max_rows7. Prompts of
1, 7 and 15 tokens exercise chunking. Twelve requests run in pairs on a one-slot,
one-worker I/O queue; three cancel before accepting input and nine publish five
tokens each. All 45 published tokens match 15 independently driven manual
session/sampler predictions. This control checks controller composition; it is
not an independent numerical engine or original-model quality reference.

Final results and command/source bindings are recorded in the
[qualification receipt](benchmarks/2026-10-03/dgx-generation/verification.json).
No original checkpoint payload or original-model performance is measured here.

The [state-only prefill qualification](benchmarks/2026-10-03/dgx-prefill-state/verification.json)
extends this fixture to **18 requests**, three cancelled and 15 publishing five
tokens. All **75 published IDs** match the same 15 manual-session predictions.
Both prefill policies run on prompts1/7/15. For two requests with prompt15 and
chunk7, actual vocabulary-head calls and vocabulary D2H copies each fall from
**14 to 10**. Single-chunk prompts retain ten of each. No inference thread is
added. Six focused native CTests pass in both Debug and ASan/UBSan; real GPU
graph/session/generation/client checks and graph/generation memcheck/initcheck
pass. This establishes work elimination and correct composition, not a measured
original-model throughput gain.

The [physical-token benchmark client](CUDA-BENCH.md) now uses this shared
controller with exact input/output IDs, explicit budgets and separate timing
intervals. Its [first original-model execution](benchmarks/2026-10-03/dgx-original-ar/verification.json)
passes with the same 32 acquired-reference output IDs.
Tokenizer/chat formatting and production worker/HTTP integration follow the same
core contract. Native GPU batching, MTP, vision, portable RAM/optional SSD state
and long-context quality/performance remain required. AR sessions now reserve
one vocabulary row and its head scratch, independently of the prefill chunk.
Bounded attention tiling, GPU candidate extraction and next-chunk PLE read-ahead
remain optimizations to implement and measure.
