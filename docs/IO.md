# Bounded C17 I/O and sparse PLE reads

`lie_io` is a shared engine component, independent of HTTP, CUDA and model
geometry. A queue has one FIFO dispatch worker, a fixed number of slots and a
completion `eventfd`. An optional fixed pool distributes independent reads
within a running job; it does not reorder queue jobs. The submitting/device owner can continue other work while
the I/O worker reads. The queue does not create a thread per request, execute
model numerics, retry failed reads, allocate during submission or manage a cache.

## Ownership and demand

`lie_io_create_notified` additionally borrows a common `lie_wake`. After
publishing READY or worker retirement it signals both the queue's FD and the
common notice, with no submission notice or notification thread. The reactor
drains the common wake before inspecting every interested queue/consumer;
individual consumers never drain it. `lie_io_notice` returns this immutable
borrow. The wake must outlive checked queue close, including partially created
helpers whose rollback join failed. Two-queue HOST controls prove direct
progress beside a blocked future, completion/exit notices and failed rollback.
Existing options/state layouts and legacy create behavior remain intact.

Creation admits 1..256 slots and up to 4096 descriptor bytes per slot against an
explicit requested-heap budget. It allocates one block before starting the worker.
Each worker requests a 512 KiB stack. `workers=0` or `1` selects one worker;
`2..64` creates that many workers at queue construction, including the FIFO
worker. Snapshot `workers` and `worker_stack_bytes` report this cost. Stacks,
guard/TLS, kernel resources and caller buffers are outside the queue heap budget;
the model owner accounts for them separately. The CUDA benchmark includes the
requested stack bytes in its total plan. A full queue returns
`LIE_IO_WOULD_BLOCK` immediately, preserving the caller's ticket.

Submission copies the descriptor into aligned queue storage. Pointers inside
that descriptor remain loans: bindings and input IDs must stay immutable, and
mutable output/scratch buffers must remain exclusive, until explicit release.
Jobs execute FIFO by a monotonic generation. The creator thread submits, takes,
releases and drains; other threads may cancel, stop or inspect snapshots while
the queue lifetime is pinned externally.

The slot progresses through queued, running, ready and borrowed states. Taking
a completed result borrows its descriptor and keeps the slot occupied. Release
returns capacity only after every consumer has finished, including asynchronous
host-to-device transfers. Old or foreign tickets cannot release a reused slot.

The creator drains the borrowed eventfd **before** inspecting results and state,
then takes available results until `WOULD_BLOCK` or `CLOSED`. Alternatively,
`lie_io_take_ticket` takes only a named ready result, preserving other sessions'
results. Queued/running returns `WOULD_BLOCK`, borrowed returns `BUSY`, and stale,
foreign or released tickets return `INVALID`. It never drains the FD or changes
FIFO worker execution. A shared reactor drains once then inspects **every**
interested session, even if another session already consumed its own results.
Notifications coalesce; worker exit also notifies. No periodic polling is required in a client.
Calls use a short mutex, and the worker runs the callback outside that mutex.
This is bounded asynchronous dispatch, not a lock-free queue.

`lie_io_is_owner` tests creator ownership without mutating the queue. Snapshot
`argument_bytes` reports the configured per-slot descriptor capacity, allowing
session compatibility checks before mutation. As with other borrowed getters,
the queue must remain alive during the call.

## Cancellation and retirement

The generic `lie_io_pool` supplies a separate `lie_io_batch` for two concurrent
current/future I/O callers sharing one gather-worker ceiling. Creation allocates
planned metadata only. Legacy constructors admit64 items per batch; additive
sized constructors admit the complete original per-file job count without
64-item barriers. Two caller batches share one planned ring/result storage.
Submitted items grow workers lazily to the admitted bound,
using idle-worker credits; each stack is512 KiB and budgeted outside heap.
The inference creator and recursive same-pool worker calls refuse. All invoked
items finish before named batch return, including errors; lowest item failure
wins deterministically. Caller pressure refuses before submission. Close
refuses active batches before mutation, then retains the pool through actual
worker exits/notices and checked joins, including partial lazy startup failure.
The original-cycle model pipeline now selects generic read-only maps and
original duplicate-preserving row jobs through this provider; the legacy
sorted/coalesced pread entry remains separately named. [Mapped row contract](ROW-GATHER.md).
1/4/16-worker two-caller controls with64/257 complete items, reuse/error and partial create/join HOST controls pass
Debug/Release/ASan/UBSan/LeakSanitizer. [Model integration scope](READ-AHEAD.md).

Cancellation before dispatch suppresses the callback. Cancellation after dispatch
is a cooperative latch: the callback may finish its current read, and ownership
does not change. A ready cancellation is visible when the creator takes the
result. Once a result is borrowed, queue cancellation returns `BUSY`; downstream
cancellation and retirement belong to the consuming owner.

A result preserves the callback's actual status and error independently of its
cancellation flag. Use data only when status is `LIE_OK` **and** cancelled is zero.
An I/O error affects its job; model poisoning or request policy belongs to the
model owner. The queue never silently retries or treats errors as cache misses.

`stop` closes admission, cancels queued/running/ready work and wakes the worker.
Borrowed results stay pinned. `close` refuses until all callbacks finish, the
worker signals retirement and every result has been released. It then joins
the worker before freeing storage. A failed join retains the handle. There is
no forced thread cancellation, abandoned blocking read or early buffer free.
All external callers must be quiescent before destruction.

## Fixed pool for independent reads

Inside its running callback, `lie_io_task_batch` returns a borrowed dispatcher
when the pool has more than one worker (otherwise NULL). It accepts 1..64 items,
with disjoint writable spans and immutable shared bindings. The FIFO worker
participates alongside the precreated helpers; dispatch allocates nothing and
starts no threads. Nested dispatch and calls from helpers/foreign threads are
rejected. It is a blocking barrier on the I/O owner, independent of the inference
owner and HTTP reactor. It performs no CPU model forward.

Every started item finishes before dispatch returns. Failures return the status
and diagnostic of the lowest failing item index after all items drain; they do
not release buffers while another read is running. Cancellation remains a latch
on the enclosing job, without forced thread cancellation or read abandonment.
Queue shutdown joins every worker, remembers successful joins across a failed
join retry, and retains the handle on failure. A rollback join failure during
creation also returns a stopped handle for explicit retirement.

The policy is informed by the MIT TensorFold native SSD reader in recipe patch
0003 at `c506d4c1498a32be7f8f9bd5555a2105caea9c10`. LIE owns this C17 queue,
contracts and lifetimes; it has no process-lifetime singleton or Python fallback.
More I/O workers are not additional inference owners, and their presence alone
establishes no throughput or reactive speedup.

## PLE integration

`lie_qwen_ple_read_run` adapts the existing checked sparse gather to this queue.
Submit a `lie_qwen_ple_read` descriptor containing verified weights, selected
head-row IDs, output and scratch spans. The completion's copied descriptor
contains gather statistics. Hash derivation and accepted token history remain
separate; a read never commits model state.

The PLE binding and its weight index must outlive every job and consumer.
Verification/reverification is exclusive; do not mutate or close them while
readers hold loans. Gather validates sizes, aliases and row IDs before reading.
A cancellation observed before gather avoids it; once gather starts it may
finish before cancellation is delivered. Its constituent reads retain their
existing 1 MiB bound and duplicate/coalescing behavior. The new optional gather
dispatch groups up to 64 disjoint spans in that same 1 MiB scratch window. It
finishes the group before reusing scratch and rechecks every participating file
after all groups. Serial callers retain a NULL dispatcher; weight/model binding
code does not create or own threads. Failed data is invalid.

The output can be caller-owned pinned host memory. After taking a successful
result, a CUDA owner may submit H2D, record completion, and retain the result
until that transfer completes. The I/O worker calls no CUDA API and cannot
acquire device ownership accidentally. The original 32 GB table stays on disk;
only selected quantized rows are read, with no CPU dequantization/forward.
This table access is separate from optional, default-off SSD KV persistence.

## Verification and remaining integration

CPU fixtures use deterministic barriers to hold a callback/read while the creator
continues submitting, cancelling and inspecting ownership. They cover saturation,
FIFO, descriptor copying, stale tickets, owner rejection, coalesced notification,
active/queued/ready cancellation, borrowed-result shutdown, join retention and
2048 reuse cycles without new allocations or threads. Six creation/retirement
resource failure boundaries and every observed synthetic PLE read boundary are
injected. ASan/UBSan checks cover these C lifetimes, separately from GPU checks.

The original-row fixture compares asynchronous results and stats with the
previously qualified synchronous gather. Wrapped reads confirm that payload I/O
runs off the creator thread. A CUDA variant uses pinned host output and checks
exact H2D/D2H bytes while the result remains borrowed; shutdown refuses early
retirement. A short transfer may finish before that refusal is observed: this
tests explicit ownership, not a measured overlap interval.

On the dedicated `.158`, **32/32 native Debug and ASan/UBSan CTests** pass with
leak detection, including 33 injected synthetic read failures. Original CPU,
ASan and GPU staging cases agree exactly: one token reads 16 unique rows/1600
bytes; 33 tokens read 280 unique rows/28000 bytes and produce 52800 staging bytes.
Each original arm reads both cases synchronously and asynchronously, totaling
59200 logical table bytes plus 280 hash-constant bytes. CUDA memcheck passes both
synthetic and original staging. No new numerical kernel is added.

The [receipt](benchmarks/2026-10-03/dgx-io/verification.json) retains **26 native
attempts (24 pass)** and two immutable source capsules. Both TSAN layouts, PIE
and non-PIE, fail at startup with `unexpected memory mapping` (CTest exit 8).
No TSAN coverage is claimed; ASan and deterministic barriers do not replace a
race detector. No machine or ASLR setting was changed. Postflight at
**2026-10-02 22:40:10.758164 UTC** verifies all 52 recorded owned identities
absent, the same lease free and 114 collected files by hash. Reference identity
and checkpoint metadata/shard stats remain unchanged. These checks do not
establish a complete model forward, generation, physical cold-SSD traffic or
throughput gains.

The [staged text graph](CUDA-QWEN-GRAPH.md) now yields at each PLE requirement.
Its synthetic GPU fixture submits a real sparse gather before graph stages and
retains the I/O result and state hold until device consumption completes. One
I/O worker serves all windows. The fixture checks those lifetimes with explicit
GPU drains; it does not measure overlap or implement the production reactor.

The reusable [CUDA completion bridge](CUDA-COMPLETION.md) supplies device
notice/error observation beside this I/O queue's completion FD. The
[shared Qwen session](CUDA-QWEN-SESSION.md) now submits every current-window PLE
read before graph stages and retains its result through GPU consumption. Two
sessions interleave on one queue and consume only their own tickets. Its native
36/36 Debug/ASan suites cover the new named-ticket API; CUDA memcheck/initcheck
also cover session cancellation, admission pressure and an injected read error.
Next-chunk read-ahead, production core dispatch and committed output remain work.
Full sampling, MTP, vision, RAM/optional SSD state, long-context quality and
matched C1/concurrent performance remain part of the port. The existing executor
ABI 2 still promises completed calls; queue submission is not such an outcome
and adds no advertised executor capability.
