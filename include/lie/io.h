/* SPDX-License-Identifier: MIT */
#ifndef LIE_IO_H
#define LIE_IO_H
#include "lie/executor.h"
#include "lie/io_batch.h"
#include "lie/wake.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_IO_WORKER_STACK_BYTES (512u*1024u)
typedef struct lie_io lie_io;
typedef struct lie_io_task lie_io_task;
typedef enum {
    LIE_IO_OK, LIE_IO_WOULD_BLOCK, LIE_IO_BUSY, LIE_IO_CLOSED,
    LIE_IO_INVALID, LIE_IO_NOMEM, LIE_IO_WRONG_OWNER, LIE_IO_FAILED
} lie_io_status;
typedef struct { uint32_t slots;size_t argument_bytes,memory_budget_bytes;uint32_t workers; } lie_io_options;
typedef struct { const lie_io *owner;uint64_t generation;uint32_t slot; } lie_io_ticket;
/* One bounded blocking-I/O worker. Arguments are an owned, max_align_t-aligned
 * copy of the submitted descriptor, writable only inside the callback.
 * Pointers inside it remain borrowed: retain bindings/inputs/destinations until
 * release, and keep mutable buffers exclusive to this job. No GPU ownership,
 * HTTP, implicit cache, retry, CPU model forward or per-request thread.
 * Task/copy pointers are borrowed only for the callback; do not retain them.
 * Cancellation is cooperative, never pthread_cancel or I/O preemption. */
typedef lie_status (*lie_io_run)(const lie_io_task *,void *,size_t,lie_error *);
typedef struct {
    lie_io_ticket ticket;
    lie_status status; /* Actual callback status; queued cancellation = CANCELLED. */
    lie_error error;
    uint32_t invoked,cancelled;
    const void *arguments; /* Immutable loan until release. */
    size_t argument_bytes;
} lie_io_result;
typedef struct {
    size_t storage_bytes;
    size_t argument_bytes;
    uint32_t capacity,queued,running,ready,borrowed,stopping,worker_done;
    uint64_t submitted,invoked,completed,cancelled;
    uint32_t workers;
    size_t worker_stack_bytes; /* Explicit requested stacks; excludes guards/TLS. */
} lie_io_state;
/* Limits: 1..256 slots, 0..4096 descriptor bytes per slot. Storage counts the
 * queue's requested heap bytes only, not pthread stacks or caller buffers.
 * workers=0 or 1 keeps one FIFO worker; 2..64 precreates an I/O-only pool.
 * Every worker requests a 512 KiB stack, reported separately in snapshots.
 * Budget refusal precedes allocation, eventfd or thread creation. */
lie_io_status lie_io_storage(const lie_io_options *,size_t *);
/* On a failed rollback join, returns FAILED with a stopped handle in *out;
 * retain it and retry close. Other creation failures leave *out unchanged. */
lie_io_status lie_io_create(const lie_io_options *,lie_io **);
/* Additive shared reactor notice. After publishing READY or worker retirement,
 * signal both the queue's own FD and this borrowed wake. The creator drains
 * the shared wake BEFORE observing every interested queue/consumer. It must
 * outlive every producer through checked queue close, including partial
 * creation/failed joins. No notification on submission and no new thread.
 * Options/state layouts and legacy create behavior are unchanged. */
lie_io_status lie_io_create_notified(const lie_io_options *,lie_wake *,lie_io **);
lie_wake *lie_io_notice(const lie_io *); /* borrowed, immutable through checked close */
/* Creator-thread submission/consumption. Success pins one slot and its pointer
 * loans until release, including failed/cancelled outcomes. Admission never
 * waits for capacity or executes I/O inline; descriptor copying allocates nothing.
 * A full queue returns WOULD_BLOCK. Tickets cannot wrap or match a reused slot. */
lie_io_status lie_io_submit(lie_io *,lie_io_run,const void *,size_t,lie_io_ticket *);
lie_io_status lie_io_take(lie_io *,lie_io_result *);
/* Claim only this ticket, leaving other READY slots untouched. Queued/running
 * returns WOULD_BLOCK, already borrowed returns BUSY, stale returns INVALID.
 * The shared reactor drains the queue FD once, then inspects every session;
 * taking one named result does not drain notifications for other consumers. */
lie_io_status lie_io_take_ticket(lie_io *,lie_io_ticket,lie_io_result *);
/* Release only after all uses, including asynchronous H2D transfers, complete.
 * Merely taking a result does not return capacity. */
lie_io_status lie_io_release(lie_io *,lie_io_ticket);
/* Thread-safe latches/snapshot, externally pinned queue lifetime. Cancellation
 * before dispatch suppresses the callback; after dispatch it may finish. A
 * ready cancellation is reflected by take. A borrowed result returns BUSY:
 * downstream cancellation/retirement then belongs to its consuming owner.
 * On take, use data only if status==OK AND cancelled==0. */
lie_io_status lie_io_cancel(lie_io *,lie_io_ticket);
lie_io_status lie_io_stop(lie_io *);
lie_io_status lie_io_snapshot(lie_io *,lie_io_state *);
int lie_io_task_cancelled(const lie_io_task *);
/* Borrow only inside the running FIFO callback. run accepts 1..64 independent
 * items and drains the fixed helper pool before returning. The FIFO worker
 * participates; nested/helper-thread dispatch is rejected. No per-call thread
 * or allocation, no preemption. Lowest-index failure is returned after all
 * items finish. Queued-job cancellation behavior is unchanged. */
const lie_io_batch *lie_io_task_batch(const lie_io_task *);
/* Borrowed completion eventfd; never close/write externally. Creator drains
 * BEFORE inspecting results/state. Notifications coalesce; no periodic polling.
 * Worker exit also notifies, allowing nonblocking stopped-state observation. */
int lie_io_fd(const lie_io *);
int lie_io_is_owner(const lie_io *);
lie_io_status lie_io_drain(lie_io *);
/* Creator-only teardown after stop, worker_done and release of EVERY result.
 * Otherwise BUSY with no mutation. Joins only after the worker signals retirement;
 * never abandons a blocking read. External callers must be quiescent before close. */
lie_io_status lie_io_close(lie_io **);
#ifdef __cplusplus
}
#endif
#endif
