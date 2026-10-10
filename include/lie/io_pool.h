/* SPDX-License-Identifier: MIT */
#ifndef LIE_IO_POOL_H
#define LIE_IO_POOL_H
#include "lie/io_batch.h"
#include "lie/wake.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_io_pool lie_io_pool;
/* workers is the maximum number of participants for one batch, including
 * the dispatch caller; the pool creates at most workers-1 helper threads. */
typedef struct { uint32_t workers;uint64_t memory_budget_bytes; } lie_io_pool_options;
typedef struct {
    uint32_t workers,threads_started,threads_done,active_batches,queued,running,stopping,failed;
    uint64_t storage_bytes,worker_stack_bytes; /* Maximum helper stacks; excludes the participating caller. */
} lie_io_pool_state;
/* Shared gather workers for independent current/future dispatch lanes.
 * Two concurrent batches, each1..64 items by default; the dispatch caller and
 * persistent helpers dynamically claim every queued item, matching the native
 * SSD reader's caller-plus-helper work loop. Required helpers start and the
 * complete FIFO batch is queued before workers wake. Immutable callback/context
 * loans last through actual completion. Fixed metadata, lazy workers up to the
 * admitted bound, FIFO item submission and first-observed-error propagation;
 * an error abandons unclaimed items and drains callbacks already in flight.
 * No model/GPU/HTTP policy. Worker stacks are512KiB, outside heap budget. */
lie_status lie_io_pool_plan(const lie_io_pool_options *,size_t *,lie_error *);
/* Sized variant admits the complete original per-file gather submission,
 * without introducing a barrier after every64 jobs.1..1048576 items/batch. */
lie_status lie_io_pool_plan_sized(const lie_io_pool_options *,uint32_t max_items,size_t *,lie_error *);
/* Creates metadata/synchronization only. No worker or payload read. Borrowed
 * notice outlives checked close, including failed lazy worker creation. */
lie_status lie_io_pool_create(const lie_io_pool_options *,lie_wake *,lie_io_pool **,lie_error *);
lie_status lie_io_pool_create_sized(const lie_io_pool_options *,uint32_t max_items,lie_wake *,lie_io_pool **,lie_error *);
/* Borrowed immutable provider. run is called from an I/O dispatch worker;
 * that caller participates in dynamically claiming batch items and waits for
 * completion, never on the inference creator. Creator and
 * recursive same-pool worker calls refuse. Full batch pressure refuses before
 * item submission. Actual item work survives a different batch's failure. */
const lie_io_batch *lie_io_pool_batch(const lie_io_pool *);
lie_status lie_io_pool_snapshot(lie_io_pool *,lie_io_pool_state *,lie_error *);
lie_status lie_io_pool_stop(lie_io_pool *,lie_error *);
/* Active caller batches refuse before mutation. Otherwise stop and retain
 * until all worker exits are published to notice, then join/free. INVALID
 * means wait on borrowed notice, drain before inspection and retry close. */
lie_status lie_io_pool_close(lie_io_pool **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
