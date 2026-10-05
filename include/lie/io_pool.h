/* SPDX-License-Identifier: MIT */
#ifndef LIE_IO_POOL_H
#define LIE_IO_POOL_H
#include "lie/io_batch.h"
#include "lie/wake.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_io_pool lie_io_pool;
typedef struct { uint32_t workers;uint64_t memory_budget_bytes; } lie_io_pool_options;
typedef struct {
    uint32_t workers,threads_started,threads_done,active_batches,queued,running,stopping,failed;
    uint64_t storage_bytes,worker_stack_bytes;
} lie_io_pool_state;
/* Shared gather workers for independent current/future dispatch lanes.
 * Two concurrent batches, each1..64 items by default; immutable callback/context loans
 * last through actual completion. Fixed metadata, lazy workers up to the
 * admitted bound, FIFO item submission and ordered first-error consumption.
 * No model/GPU/HTTP policy. Worker stacks are512KiB, outside heap budget. */
lie_status lie_io_pool_plan(const lie_io_pool_options *,size_t *,lie_error *);
/* Sized variant admits the complete original per-file gather submission,
 * without introducing a barrier after every64 jobs.1..1048576 items/batch. */
lie_status lie_io_pool_plan_sized(const lie_io_pool_options *,uint32_t max_items,size_t *,lie_error *);
/* Creates metadata/synchronization only. No worker or payload read. Borrowed
 * notice outlives checked close, including failed lazy worker creation. */
lie_status lie_io_pool_create(const lie_io_pool_options *,lie_wake *,lie_io_pool **,lie_error *);
lie_status lie_io_pool_create_sized(const lie_io_pool_options *,uint32_t max_items,lie_wake *,lie_io_pool **,lie_error *);
/* Borrowed immutable provider. run is called from I/O dispatch workers only;
 * it waits for its named items, never on the inference creator. Creator and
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
