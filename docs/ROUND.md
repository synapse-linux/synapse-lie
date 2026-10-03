# Shared confirmed-window credit gate

`lie_round` is a C17 core component independent of model, GPU, HTTP and Python.
The headless `lie_core` target exports it through
[`lie/round.h`](../include/lie/round.h). It creates no threads, performs no
numerical work and never blocks waiting for demand. It is a foundation for
the full TensorFold provider integration; the completed baseline's JSON boundary
does not yet call it. Its CPU fixtures are not GPU or performance qualification.

## Ownership and bounded state

The device producer creates a gate with a borrowed `lie_flow`, maximum confirmed
window quantum1–64, vocabulary and metadata budget. The flow must outlive every
gate call. Its frames must hold at least quantum32-bit IDs. `lie_round_storage`
accounts for the gate and fixed staging array; the flow's own storage remains a
separate explicit budget. Gate operations allocate nothing after creation.

Only the creator calls begin/accept/pump/fail/finish. Consumers use the shared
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

After the whole numerical window completes, `lie_round_accept` validates all
confirmed IDs before publishing any. A quantum8 result with only one credit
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

Terminal metadata must be published before accept(finish=1) or finish(). With
staged output, completion waits until the final credited chunk is published.
`pump`/`finish` return `CLOSED` once the flow is terminal; inspect the flow end to
distinguish completion, cancellation and error. Invalid ID/window results retain
the running loan, requiring explicit failure after device completion. Cancel
that wins before begin prevents dispatch; later confirmed completion is
discarded through the original flow semantics. No GPU preemption is implied.

Independent gates permit one blocked row and another ready row. The numerical
provider must supply safe batch selection; this helper does not alter a model's
stream dictionaries, memory gate, cached states or scheduling itself.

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

Next: connect complete numerical admission/round/completion events to this
shared contract, validate zero-demand behavior on the GPU, and repeat full
token/performance controls through the core. Python/Torch/Triton remain inside
the adapter during this stage; autonomous numerical C17 ownership, production
HTTP binding and extended128K/256K physical contexts are separate gates.
