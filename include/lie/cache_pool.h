/* SPDX-License-Identifier: MIT */
#ifndef LIE_CACHE_POOL_H
#define LIE_CACHE_POOL_H
#include "lie/cache_storage.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Creator-owned, single ordered backend queue. Default native Torch policy at
 * 9186a08b2c: 512-byte requests, separate <=1MiB and large pools, 2MiB/20MiB/
 * rounded2MiB segments, best fit, native segment-registration/address ties,
 * prefix split and neighbor coalescing.
 * This is independent C17 policy, not a Torch compiled dependency. Explicit
 * nondefault allocator configurations/capture/cross-queue event recording are
 * outside this constructor's contract. Backend queue identity is immutable.
 * Pointer retirement makes storage reusable only by subsequent same-queue
 * work; it does not signify device completion or physical release. */
#define LIE_CACHE_POOL_ABI 1u
typedef struct lie_cache_pool lie_cache_pool;
typedef struct {
    uint32_t abi_version,struct_bytes,max_blocks,max_segments;
    uint64_t budget_bytes;
} lie_cache_pool_options;
typedef struct {
    uint32_t abi_version,struct_bytes;
    /* LIE_RESOURCE_LIMIT with NULL output denotes recoverable device OOM;
     * empty wholly idle segments and retry once, as the native default profile.
     * Other failures poison the pool. An output on failure stays owned.
     * release must safely deallocate a wholly idle segment despite preceding
     * queued readers (native CUDA free provides this ordering). Failed release
     * retains the segment. No unordered consumer may use pooled storage. */
    lie_status (*allocate)(void *,uint64_t,void **,lie_error *);
    lie_status (*release)(void *,lie_cache_buffer,lie_error *);
    lie_status (*drain)(void *,lie_error *);
} lie_cache_pool_ops;
typedef struct {
    uint64_t requested_bytes,allocated_bytes,reserved_bytes,peak_reserved_bytes;
    uint32_t segments,blocks,failed;
} lie_cache_pool_status;
/* Metadata only; no raw allocation or device work during creation. */
lie_status lie_cache_pool_create(const lie_cache_pool_options *,const lie_cache_pool_ops *,void *,lie_cache_pool **,lie_error *);
/* Pure bounded metadata accounting; does not allocate or call the backend. */
lie_status lie_cache_pool_metadata(const lie_cache_pool_options *,uint64_t *,lie_error *);
/* Additive native multi-queue profile. Same rounding, segment, best-fit and
 * split/coalesce policy, with allocation-queue keys and original record_stream
 * delayed free. Fixed queue/event admission; metadata-only construction.
 * Explicit worker borrows enable serialized foreign preparation calls. Legacy
 * creator-only APIs/constructor remain creator-only and single-queue.
 * Backend callbacks run under a recursive pool lock and must not call model
 * forward. Queue keys identify borrowed actual queues, not worker numbers. */
typedef struct {
    uint32_t abi_version,struct_bytes;
    /* record can retain an event output on failure; a retry records/reuses that
     * handle. poll/wait run only after successful record. release returns a
     * completed event to its reusable backend event pool. */
    lie_status (*record)(void *,uintptr_t queue,void **event,lie_error *);
    lie_status (*poll)(void *,void *event,uint32_t *ready,lie_error *);
    lie_status (*wait)(void *,void *event,lie_error *);
    lie_status (*release)(void *,void **event,lie_error *);
} lie_cache_pool_events;
lie_status lie_cache_pool_metadata_queued(const lie_cache_pool_options *,uint32_t max_queues,
    uint32_t max_events,uint64_t *,lie_error *);
lie_status lie_cache_pool_create_queued(const lie_cache_pool_options *,const lie_cache_pool_ops *,
    void *,const lie_cache_pool_events *,uintptr_t primary_queue,uint32_t max_queues,
    uint32_t max_events,lie_cache_pool **,lie_error *);
lie_status lie_cache_pool_pin_workers(lie_cache_pool *,lie_error *);
lie_status lie_cache_pool_unpin_workers(lie_cache_pool *,lie_error *);
lie_status lie_cache_pool_allocate_queue(lie_cache_pool *,uintptr_t,uint64_t,void **,lie_error *);
lie_status lie_cache_pool_record_stream(lie_cache_pool *,lie_cache_buffer,uintptr_t,lie_error *);
lie_status lie_cache_pool_retire_queue(lie_cache_pool *,uintptr_t,lie_cache_buffer,lie_error *);
typedef struct {uint32_t queues,worker_borrows,pending_events,retiring_loans;} lie_cache_pool_queue_status;
lie_status lie_cache_pool_snapshot_queues(lie_cache_pool *,lie_cache_pool_queue_status *,lie_error *);
/* Original graph-private small/large allocation domains. The finite metadata
 * registry shares the parent byte/segment/block limits; it is not a second
 * allocator or cudaMallocAsync pool. A scope routes only its actual queue.
 * Begin retains one graph reference before capture; end removes routing but
 * preserves that reference until the graph/executable are destroyed. */
typedef struct {lie_cache_pool *owner;uint64_t generation;uint32_t slot;} lie_cache_pool_private_ticket;
typedef struct {
    uint32_t handles,graph_references,active_scopes,private_segments;
    uint64_t private_reserved_bytes;
} lie_cache_pool_private_state;
lie_status lie_cache_pool_private_open(lie_cache_pool *,lie_cache_pool_private_ticket *,lie_error *);
lie_status lie_cache_pool_private_begin(lie_cache_pool *,lie_cache_pool_private_ticket,uintptr_t queue,lie_error *);
lie_status lie_cache_pool_private_end(lie_cache_pool *,lie_cache_pool_private_ticket,lie_error *);
lie_status lie_cache_pool_private_release(lie_cache_pool *,lie_cache_pool_private_ticket,lie_error *);
lie_status lie_cache_pool_private_close(lie_cache_pool *,lie_cache_pool_private_ticket *,lie_error *);
lie_status lie_cache_pool_private_snapshot(lie_cache_pool *,lie_cache_pool_private_state *,lie_error *);
lie_status lie_cache_pool_allocate(lie_cache_pool *,uint64_t,void **,lie_error *);
lie_status lie_cache_pool_retire(lie_cache_pool *,lie_cache_buffer,lie_error *);
/* Creator retirement follows the actual allocation queue recorded in the
 * block, including transferred ReadAhead cuts and capture-private temporaries. */
lie_status lie_cache_pool_retire_origin(lie_cache_pool *,lie_cache_buffer,lie_error *);
/* Releases wholly idle large segments first, then small, in native
 * stream/size/segment-registration/address order.
 * Split segments with any live allocation stay reserved. No extra group wait
 * is inserted by the pool; backend release supplies deallocation safety. */
lie_status lie_cache_pool_empty(lie_cache_pool *,lie_error *);
lie_status lie_cache_pool_snapshot(lie_cache_pool *,lie_cache_pool_status *,lie_error *);
/* No outstanding allocation loans. Drain/release errors retain the handle. */
lie_status lie_cache_pool_close(lie_cache_pool **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
