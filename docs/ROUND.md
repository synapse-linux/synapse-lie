# Shared confirmed-window credit gate

`lie_round` is a C17 core component independent of model, GPU, HTTP and Python.
The headless `lie_core` target exports it through
[`lie/round.h`](../include/lie/round.h). It creates no threads, performs no
numerical work and never blocks waiting for demand. The opt-in full TensorFold
adapter now calls this shared C source through `liblie_round_bridge.so` before
original admission and round calls. Python owns the unchanged numerical path
inside the adapter; C owns output credits, bounded frames and window retirement.
This is distinct from the production `lie_core_submit` provider integration.

## Ownership and bounded state

The device producer creates a gate with a borrowed `lie_flow`, maximum confirmed
window quantum1–64, vocabulary and metadata budget. The flow must outlive every
gate call. Its frames must hold at least quantum32-bit IDs. `lie_round_storage`
accounts for the gate and fixed staging array; the flow's own storage remains a
separate explicit budget. Gate operations allocate nothing after creation.

Only the creator calls begin/emit/complete/accept/pump/fail/finish. Consumers use the shared
flow's demand, FIFO output loans and output notifications. Cross-thread
`lie_round_snapshot` returns a mutex-protected copy. Destruction may occur after
external quiescence; it refuses running numerical work, retained confirmed
output or an ACTIVE flow and never destroys the borrowed flow.

## Dispatch, confirmed output and cancellation

`lie_round_begin` drains staged output first, then reserves available credits
and wins the flow's dispatch gate. `WOULD_BLOCK` permits no new numerical step.
The producer remains the sole drain owner of `WORK_READY`; a host reactor drains
the eventfd before checking the level state. This component creates no timer,
thread or periodic polling loop.

`lie_round_emit` validates each complete confirmed callback before publishing
any of its IDs. The original first-token callback may precede further draft
work in the same numerical round; deferring it until round return would change
first-token timing. An independent `lie_flow_hold` device-span pin therefore
outlives early output frames and their consumer release. `lie_round_complete`
retires that pin only after the provider's completed numerical call. Terminal
observation and flow destruction wait for the pin as well as data loans.
This pin is lifetime bookkeeping, not a CUDA event or GPU synchronization.
The provider must establish actual device completion wherever borrowed device
resources require it; callback return alone is not such evidence.

For providers with one callback after completed work, `lie_round_accept` combines
emit and complete. A quantum8 result with only one credit
publishes one ID and retains the other seven in fixed storage. Another
numerical step is refused until those seven drain. Later credits flush the
existing IDs through `lie_round_pump`; they do not cause another model call.
The model's window, MTP depth, acceptance rule and sampling are not shrunk to
client demand. Upstream proposals are never output credits or staged IDs.

An empty completed step, such as a prompt piece, uses
`lie_flow_return_empty`: a RUNNING reservation is retired and all unused credits
are refunded without ending an ACTIVE flow. Cancellation still requires actual
device completion before the reservation can be retired. Existing AR executor
validation of zero emitted tokens without stop is unchanged.

Terminal metadata must be published before complete(finish=1), accept(finish=1) or finish(). With
staged output, completion waits until the final credited chunk is published.
`pump`/`finish` return `CLOSED` once the flow is terminal; inspect the flow end to
distinguish completion, cancellation and error. Invalid ID/window results retain
the running loan, requiring explicit failure after device completion. Cancel
that wins before begin prevents dispatch; later confirmed completion is
discarded through the original flow semantics. No GPU preemption is implied.

Independent gates permit one blocked row and another ready row. The numerical
provider must supply safe batch selection; this helper does not alter a model's
stream dictionaries, memory gate, cached states or scheduling itself. The first
TensorFold adapter gates the **whole original batch**: a row without demand can
still delay ready peers. Original `round()` can contain several internal prompt
passes; this adapter does not insert a new gate between those passes or claim
fine-grained GPU preemption.

## Complete-path adapter

`lie_tensorfold_path_enable_reactive` is an explicit creator-thread addition to
the experimental ABI2, before any inference. The numerical engine remains the
complete source at its recorded pin plus official patch. Its original device
worker and numerical/memory methods remain in use. The adapter replaces the
unbounded token-message queue with borrowed C output frames; the upstream reply
queue carries only completed stats or an error. It drains `WORK_READY` before
checking demand and waits on that fd if blocked. The consumer copies confirmed
IDs, releases each loan and returns that frame's credits through the C API.
Python/Torch/Triton types never enter public C contracts.

The benchmark enables the bridge with `--reactive-library /absolute/library.so`;
default `--reactive-credit 8` preserves the full MTP6 window, including the first
token plus a joined decode burst. `--reactive-credit 1` tests partial publication
without changing model depth. `--reactive-credit 0 --reactive-hold-ms 250` tests
admission without demand before granting credits; this deliberately delayed
control is excluded from performance comparisons. The controller records the
library hash, complete original token witnesses and per-request C counters.

The gate creates no thread. The adapter retains one original numerical worker
and a request-caller pool of width equal to the tested concurrency. Its caller
consumes C output. Compared with the original synchronous C1 entry this adds
one request-caller thread; C2/C4 retain the original pool width. Numerical worker
count, request threads and library/I/O threads are distinct. This topology alone
cannot establish a speedup.

## Observable counters and qualification

The typed snapshot exposes numerical dispatches, empty completed steps, model
confirmed tokens, tokens published into the flow, staged tokens, in-flight state,
finishing state and storage bytes. Published tokens are flow commits, not
network delivery or successful client receipt. Stage flushes do not increment
numerical dispatches. Counts do not establish a reactive speedup.

Dedicated .158 Debug/Release/ASan/UBSan each pass seven focused CTests:
confirmed-window lifetime/credits, existing flow regression, existing generation
regression and four completed-boundary/thermal/metadata suites. Window fixtures
cover partial demand without window truncation, staged terminal ordering,
no-output prompt pieces and saturated credits, capacity/row isolation,
cross-thread refusals/snapshots, invalid entire spans and cancellation before/
during/after output. No model forward occurs.

The initial capsule omitted a metadata fixture: Debug has6/7 passing tests,
CTest8/controller125, including successful new window/flow/generation cases.
Its failure remains. Corrected capsule84d5e7effddc48ac has326 verified files;
all three native arms/controller exit0. No dependency installation, tuning,
service change or GPU build occurs. Reference remains stopped and GPU free.
[CPU qualification](benchmarks/2026-10-03/round-core/qualification.json),
[source/process verification](benchmarks/2026-10-03/round-core/verification.json),
[independent retirement](benchmarks/2026-10-03/round-core/postflight.json).

The subsequent adapter capsulef5831a6e60a3dcca verifies328 files. Dedicated .158
Debug/Release/ASan/UBSan each pass8 focused CTests, including six integer-only
cases against the actual original scheduler: full and partial credits, C4,
zero-demand C1/C4 and error retirement. Expanded C lifetime fixtures cover
early first output while the device span remains active, whole-step output
overflow and cancellation with delayed terminal visibility. These are CPU
fixtures, with no model forward. The later corrected capsulea52f28d77a56e8b1
passes all8 suites per mode and eight integer scheduler cases, adding
per-stream errors and refused admissions. The retained preceding Release race
has CTest8/controller125; quiescent final cleanup now also retires registrations
that never entered the original decoder's live/drop lists.
Original-weight GPU demand/token/performance qualification completes separately:
all122 full sequences and14 demand prefixes match. See the
[matched measurements](TENSORFOLD-REACTIVE.md). Python/Torch/Triton remain inside the
adapter; autonomous numerical C17 ownership, production HTTP binding and
extended128K/256K physical contexts are separate gates.
