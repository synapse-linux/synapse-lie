/* SPDX-License-Identifier: MIT */
#ifndef LIE_READ_AHEAD_H
#define LIE_READ_AHEAD_H
#include "lie/io.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_read_ahead lie_read_ahead;
typedef struct {
    uint32_t depth,slots;
    size_t key_bytes,memory_budget_bytes;
} lie_read_ahead_options;
typedef struct { const lie_read_ahead *owner;uint64_t generation;uint32_t slot; } lie_read_ahead_ticket;
/* Existing I/O worker only. key is an immutable, aligned, owned byte copy;
 * slot identifies the caller's exclusive output/scratch buffers. The reader
 * and its context/buffers outlive this owner and every released result. No
 * GPU, model, network, worker creation or per-lookup allocation in this core.
 * The reader may use lie_io_task_batch with the queue's existing helper pool. */
typedef lie_status (*lie_read_ahead_reader)(const lie_io_task *,const void *key,size_t key_bytes,uint32_t slot,void *context,lie_error *);
typedef struct {
    uint32_t ready,cancelled,invoked;
    lie_status status;lie_error error;
    const void *key;size_t key_bytes;uint32_t slot;
} lie_read_ahead_result;
typedef struct {
    size_t storage_bytes,key_bytes;
    uint32_t depth,slots,cached,pending,ready,consumers,retiring,stopping,failed;
    uint64_t submitted,hits,misses,duplicates,evicted;
} lie_read_ahead_state;
/* Storage includes metadata and a maximum byte key per physical slot. Payload
 * buffers, context, queue/worker and their lifetimes are caller obligations.
 * Slots must exceed depth, permitting a replacement before logical eviction.
 * Logical depth bounds eligible cache entries; evicted jobs retain physical
 * slots until actual I/O completion. No cancellation on ordinary eviction. */
lie_status lie_read_ahead_plan(const lie_read_ahead_options *,size_t *,lie_error *);
size_t lie_read_ahead_argument_bytes(void);
lie_status lie_read_ahead_create(lie_io *,const lie_read_ahead_options *,lie_read_ahead_reader,void *,lie_read_ahead **,lie_error *);
/* Independent future/direct lanes preserve overlap of an anticipated read
 * with an ordinary cache miss, as in upstream future-vs-caller gather. Both
 * queues are externally owned, fixed before serving, and outlive this owner.
 * create(q,...) is the explicitly shared-lane variant. The reactor drains
 * both distinct queue FDs before polling interested owners. */
lie_status lie_read_ahead_create_split(lie_io *future,lie_io *direct,const lie_read_ahead_options *,lie_read_ahead_reader,void *,lie_read_ahead **,lie_error *);
int lie_read_ahead_fd(const lie_read_ahead *,unsigned kind); /* future0/direct1, borrowed */
/* Exact byte/length equality; shapes are flattened by the model adapter.
 * Duplicate prefetch keeps insertion order and returns accepted=1 without a
 * second read. Successful new prefetch evicts the oldest eligible entry only
 * after submission succeeds. Finite queue/buffer pressure returns accepted=0
 * without eviction or a ticket; retry after the shared I/O notification. */
lie_status lie_read_ahead_prefetch(lie_read_ahead *,const void *,size_t,uint32_t *accepted,lie_error *);
/* Pop matching future once; otherwise submit the ordinary read through the
 * same reader. accepted=0 is bounded pressure, with ticket untouched. Success
 * returns an exclusive consumer ticket, even if its read is still running.
 * Multiple physical consumer loans are permitted; none may reuse a buffer. */
lie_status lie_read_ahead_gather(lie_read_ahead *,const void *,size_t,lie_read_ahead_ticket *,uint32_t *accepted,lie_error *);
/* Nonblocking owner-side collection, does not drain the shared I/O eventfd.
 * Retires evicted jobs only after their real completion. Future failures stay
 * attached to their exact key; observe exposes them when that key is consumed.
 * Reader context/output is usable only after ready, OK and not cancelled. */
lie_status lie_read_ahead_poll(lie_read_ahead *,lie_error *);
lie_status lie_read_ahead_observe(lie_read_ahead *,lie_read_ahead_ticket,lie_read_ahead_result *,lie_error *);
/* READY consumer only. Caller first proves all consumers, including async H2D,
 * are done. Pending/cancelled I/O never revokes a key/output/scratch loan. */
lie_status lie_read_ahead_release(lie_read_ahead *,lie_read_ahead_ticket,lie_error *);
lie_status lie_read_ahead_cancel(lie_read_ahead *,lie_read_ahead_ticket,lie_error *);
lie_status lie_read_ahead_snapshot(lie_read_ahead *,lie_read_ahead_state *,lie_error *);
/* Stop removes eligible futures and cooperatively cancels pending reads;
 * consumer tickets remain explicit loans. Close refuses existing consumer
 * loans before mutation, otherwise stops/polls and returns INVALID while any
 * I/O remains. No blocking wait/free/retry of numerical work. */
lie_status lie_read_ahead_stop(lie_read_ahead *,lie_error *);
lie_status lie_read_ahead_close(lie_read_ahead **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
