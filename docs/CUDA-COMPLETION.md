# C17 device completion and reactor notification

`lie_cuda_completion` connects a borrowed CUDA stream to Linux poll/epoll
notifications without a LIE completion thread. It contains no Qwen, HTTP,
sampling or output-publication logic. The separate `lie_wake` C17 component
owns an eventfd and a timerfd and can also serve other device backends. Both
components use fixed metadata, check a caller budget before allocation and
allocate nothing during arm/observe/retire. CUDA and kernel FD overhead are
outside the reported host-storage bytes.

## Completion and notice ordering

Create binds one nondefault stream on its creator thread/current device. The
stream must outlive the bridge. Arm records a CUDA event after already-submitted
producer work, then enqueues a host callback that only signals `lie_wake`.
The callback never queries CUDA, mutates model state, publishes tokens or waits
for later GPU work. The timer runs only while a completion is pending; its
1..1000 ms period is selected at creation.

This ordering follows the CUDA 13.0 contracts for
[host functions](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__EXECUTION.html)
and [events](https://docs.nvidia.com/cuda/archive/13.0.0/cuda-runtime-api/group__CUDART__EVENT.html).
The event precedes the notice, so a normal callback wake can observe completed
producer work immediately. CUDA may suppress the callback on a context error;
the timer therefore wakes the owner to query the event even without a notice.
These APIs can report asynchronous errors. No timer expiration itself establishes
completion, failure, cancellation or permission to release input storage.

The owner polls both borrowed FDs and calls `observe`, which drains notices and
timer ticks before querying the CUDA event. Not-ready returns `done=0`; success
disarms the timer and enters READY. READY remains until explicit retirement.
Monotonic tickets reject stale generations and never wrap. Notification counts
coalesce and have no result payload. The event result, not an eventfd count,
establishes completion.

A prior callback may signal after its numerical generation has been observed
and retired. This is harmless: the owner always queries the event belonging to
the current ticket. It cannot accept a newer pending generation because an old
notice arrived. The wake object is immutable to owner rearming apart from its
atomic error latch and survives every callback until checked stream drain.

## Lifetimes and error handling

The bridge retains no model inputs on the caller's behalf. The model/session
owner must keep stream, submitted buffers and I/O loans alive through completion
and must close the bridge before destroying that stream. Observing READY does
not mean the notification callback itself has returned. Even an IDLE bridge
therefore drains the bound stream during close, before freeing callback data,
event and FDs. This also handles notices from retired generations. Early close
refuses ARMED/READY; retirement requires the current READY ticket.

CUDA, timer, drain or notification failures poison the bridge. Failed creation
may return a retained handle. A failed CUDA drain/event destruction retains its
resources for checked retirement. Close never destroys or resets the borrowed
stream. Linux FD close is not retried against a potentially reused number; if
FD cleanup reports failure, the outer poisoned bridge remains for final close.
No failure is converted into successful model completion.

`lie_wake_signal` is the callback-facing operation. It writes a nonblocking
coalesced notice, retries EINTR, treats EAGAIN as an already-pending wake and
latches other errors for owner observation. Arm/drain/close are creator-only.
The generic wake component cannot prove external callback quiescence: its caller
must do that before close. CUDA's wrapper establishes it by draining its stream.
The runtime may use its own callback threads; this adds no LIE inference or
completion worker and does not imply an aggregate throughput gain.

## Shared-core integration

The [synthetic Qwen graph fixture](CUDA-QWEN-GRAPH.md) now uses both completion
FDs to wait for each sealed graph window. It observes the graph/state events
before logits or retirement. The previous explicit stream synchronization at
this completion boundary is removed. Later D2H fingerprint/logit inspections
still synchronize their own transfers and remain test instrumentation. The
bridge closes before the state's compute stream is destroyed.

This is a reusable device-to-reactor boundary, not yet an asynchronous model
executor wired into `lie_core`. Checkpoint identity, production PLE scheduling,
tokenizer/sampling, demand reservations and committed-output publication still
belong in the model/core integration. Existing executor ABI 2 completed calls
cannot be satisfied by successful arm/enqueue. State event and bridge event are
both recorded in the current fixture; their cost, callback/syscall overhead and
the error-watchdog period need measurement with original-model performance.
The bridge currently operates outside CUDA Graph capture.

## Qualification

On dedicated `.158`, **35/35 native Debug and ASan/UBSan CTests** pass with leak
detection. The final fixture counts **10000 concurrent notices** exactly and
joins the signaling thread before destruction. Nineteen injected failure/
notification cases cover 16 failure paths and three EINTR/EAGAIN controls.
They include creation, arm/disarm, event record/query, suppressed callback,
notification read/write, drain and retirement failures. A deferred CPU runtime
separately checks delayed callbacks across generations. These are ownership
checks, not numerical inference or real GPU context-fault injection. No TSAN
coverage is claimed.

The real CUDA byte fixture passes **32 generations** with notice and watchdog
paths, pending-completion refusal and exact pinned D2H bytes. Its controlled
host gate holds preceding work while the timer wakes the owner, which correctly
reports not-ready; releasing the gate permits normal completion. CUDA memcheck
reports zero errors. The complete synthetic graph then passes all **54 windows**
using completion FDs, with every emitted record and candidate-state fingerprint
identical to the preceding graph receipt. Graph memcheck/initcheck report zero
errors. Numerical kernels are unchanged; prior component racechecks remain
separate historical evidence.

The [receipt](benchmarks/2026-10-03/dgx-completion/verification.json) verifies
**25/25 native attempts**, three immutable source capsules and **108 collected
files**. Only the completion fixture changes between capsules: addition of the
concurrent notifier and correction of its wait condition to count signals before
joining. Production source is identical in all three. At **2026-10-03
00:32:26.969011 UTC**, all 50 recorded owned identities are absent and the same
lease is free. Reference identity and checkpoint metadata/shard stats are
unchanged. GPU/platform peaks are 45/61.8 C; minimum sampled MemAvailable is
13013073920 bytes. ACPI, admission estimates and reference coexistence retain
their telemetry/resource/performance limitations.

The subsequent [shared Qwen session](CUDA-QWEN-SESSION.md) now owns this bridge
beside its state/graph and bounded PLE loans. It uses one completion stage for
graph status and a second after enqueuing asynchronous last-row logits D2H.
Normal window execution has no stream drain; checked close still drains trailing
callbacks before destroying the stream. A multi-session reactor polls these FDs
only while that session is WAIT_GPU, avoiding a stale notice in a retired phase.
The session's separate synthetic qualification adds no measured throughput gain
or production core/provider capability.
