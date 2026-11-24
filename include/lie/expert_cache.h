/* SPDX-License-Identifier: MIT */
#ifndef LIE_EXPERT_CACHE_H
#define LIE_EXPERT_CACHE_H
#include "lie/expert_stream_plan.h"
#include "lie/weights.h"
#include "lie/wake.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Reusable service implementation owned by lie_core. Product clients configure
 * and observe it through core.h; they do not create per-client caches. The
 * standalone component API remains available for focused lifetime/I/O fixtures. */
#define LIE_EXPERT_CACHE_ABI 2u
#define LIE_EXPERT_CACHE_PARTS 16u /* Maximum; options.part_count is authoritative. */
#define LIE_EXPERT_CACHE_MAX_REQUESTS 64u
#define LIE_EXPERT_CACHE_MAX_SOURCES 1048576u
/* Catalogue index is the physical cache key inside one immutable model domain.
 * Router IDs remain logical: the numerical consumer uses the returned slot map
 * without changing routes/weights/combine order. Catalogue is copied. Source
 * file owners stay externally pinned until checked close (including failures).
 * Parts are opaque original encoded ranges: no fixed gate/up/down tuple,
 * model family, numerical shape or HIP/CUDA type is assumed. Each catalogue
 * declares 1..16 parts per bundle; unused descriptors must be zero. Sources
 * must be sorted by (layer,expert); duplicate logical keys are refused. */
typedef struct {
    uint32_t layer,expert,representation;
    lie_weight_source part[LIE_EXPERT_CACHE_PARTS];
} lie_expert_source;
typedef struct lie_expert_cache lie_expert_cache;
typedef struct {const lie_expert_cache *owner;uint64_t generation;uint32_t index;} lie_expert_ticket;
typedef enum { LIE_EXPERT_DEMAND, LIE_EXPERT_SEED, LIE_EXPERT_PREFETCH } lie_expert_request_kind;
typedef enum {
    LIE_EXPERT_OPTION_STARTED, LIE_EXPERT_SKIP_COLD, LIE_EXPERT_SKIP_EMPTY,
    LIE_EXPERT_SKIP_GEOMETRY, LIE_EXPERT_SKIP_CAPACITY, LIE_EXPERT_SKIP_BUSY,
    LIE_EXPERT_OPTION_OUTCOMES
} lie_expert_optional_outcome;
typedef struct {
    uint32_t abi_version,struct_bytes,slots,max_requests,max_routes,piece_bytes,part_count;
    lie_expert_topology topology;
    uint64_t model_domain,metadata_budget_bytes,device_budget_bytes,staging_budget_bytes;
} lie_expert_cache_options;
typedef struct {
    uint64_t metadata_bytes,device_bytes,staging_bytes,worker_stack_bytes;
    uint64_t stride[LIE_EXPERT_CACHE_PARTS];
} lie_expert_cache_sizes;
/* Callbacks belong exclusively to the cache creator/device thread; no GPU work
 * in the I/O worker. Allocations are exclusive, correctly aligned and disjoint.
 * On allocation failure an output is still retained for checked close.
 * copy/record may fail after submission, with or without a retained event;
 * drain must prove retirement of ALL such work before sources can be released.
 * poll is nonblocking and checks asynchronous failure, not just terminality.
 * release_event/release failures retain the concrete input for retry.
 * An asynchronous backend must signal the borrowed notice (or the executor's
 * existing completion reactor) when events complete. No GPU polling thread is
 * created; progress inspects events only when the owner dispatches it.
 * Backend/context/notice and callbacks remain pinned until checked close. */
typedef struct {
    uint32_t abi_version,struct_bytes;
    void *context;
    lie_status (*allocate)(void *,uint64_t bytes,uint32_t host,void **,lie_error *);
    lie_status (*release)(void *,void *,uint32_t host,lie_error *);
    lie_status (*copy)(void *,void *device,const void *host,size_t bytes,void **event,lie_error *);
    lie_status (*record_consumer)(void *,uintptr_t queue,void **event,lie_error *);
    lie_status (*poll)(void *,void *event,uint32_t *complete,lie_error *);
    lie_status (*release_event)(void *,void **event,lie_error *);
    lie_status (*drain)(void *,lie_error *);
} lie_expert_cache_backend;
typedef struct {
    const uint32_t *slots;uint32_t count,part_count;
    void *parts[LIE_EXPERT_CACHE_PARTS];
    uint64_t stride[LIE_EXPERT_CACHE_PARTS],model_domain;
} lie_expert_view;
typedef struct {
    uint64_t requests[3],hits[3],misses[3],joined_loads[3];
    uint64_t completed_loads,evictions,cancelled_requests,read_bytes,transfer_bytes;
    uint64_t direct_pieces,buffered_pieces,direct_refusals,prefetch_used,prefetch_unused;
    uint64_t prefetch_outcomes[LIE_EXPERT_OPTION_OUTCOMES];
    uint64_t slot_bytes,peak_slot_bytes,staging_bytes,metadata_bytes,worker_stack_bytes;
    uint32_t ready_slots,loading_slots,pinned_slots,requests_live,reads_live,copies_live;
    uint32_t failed,stopping,io_done;
    const char *priority_name;uint32_t priority_version;
    const char *ram_implementation; /* Always NOT_IMPLEMENTED; no host-hit metric. */
} lie_expert_cache_info;
/* Pure bounded sizing over descriptor lengths. No source reads/checks, device
 * allocation or worker. Includes two staging buffers with alignment envelopes,
 * finite I/O metadata and one 512 KiB worker stack (separate from heap budget).
 * Whole-model/KV/scratch/runtime/OS admission remains the enclosing owner duty. */
lie_status lie_expert_cache_plan(const lie_expert_cache_options *,const lie_expert_source *,
    uint32_t sources,lie_expert_cache_sizes *,lie_error *);
/* rules=NULL uses pinned DS4 LRU. Options and rules are copied; rules.name and
 * context remain borrowed immutable. Creates one lie_io worker, no GPU forward.
 * Partial failure may return an owner for stop/drain/checked close. Integration
 * belongs to lie_core, never a provider-owned cache or a kernel callback. The
 * common region path now drives it in CPU fixtures, not qualified numerical
 * products. No additional RAM retention exists. */
lie_status lie_expert_cache_create(const lie_expert_cache_options *,const lie_expert_source *,
    uint32_t sources,const lie_expert_cache_backend *,const lie_expert_priority_rules *,
    lie_wake *notice,lie_expert_cache **,lie_error *);
/* Owner-only, bounded, allocation-free admission. Protects ALL current hits
 * before selecting any victim. Duplicates/concurrent pending demands join the
 * same load. The entire request is admitted or refused without evicting hits.
 * Capacity pressure returns RESOURCE_LIMIT, stale/foreign keys INVALID.
 * Seed/prefetch have one shared background request slot and skip on contention;
 * foreground ready/active leases cannot be displaced by a background request.
 * Caller windows prefill at real numerical boundaries if unique keys exceed
 * capacity; the cache never changes chunk/top-k/context itself. */
lie_status lie_expert_cache_request(lie_expert_cache *,lie_expert_request_kind,
    const uint32_t *keys,uint32_t count,lie_expert_ticket *,lie_error *);
/* DS4-style next COMPLETE table, not predicted router IDs. Requires capacity
 * for both current and next complete tables and equal encoded expert geometry;
 * protects EVERY cached expert of both layers, not only selected routes.
 * One background operation; skips return OK plus an explicit outcome and leave
 * the ticket unchanged. Successful completion still needs cancel/borrow/retire.
 * File coalescing and model graph invocation are separate integration work. */
lie_status lie_expert_cache_prefetch_next(lie_expert_cache *,uint32_t current_layer,
    uint32_t next_layer,lie_expert_ticket *,lie_expert_optional_outcome *,lie_error *);
/* Bounded typed hotlist seed, scoped to this exact model domain. No discovery,
 * arbitrary commands, invented model popularity or automatic foreign hotlist.
 * limit is the already resolved model-specific automatic/explicit preload cap;
 * cold skips without I/O. Count/limit clamp to cache capacity, as DS4 seeding.
 * Empty/zero data yields SKIP_EMPTY. Model-data producers validate external
 * lists; the enclosing core owns selection, limits and admission. */
lie_status lie_expert_cache_seed(lie_expert_cache *,uint64_t model_domain,
    const uint32_t *keys,uint32_t count,uint32_t limit,uint32_t cold,
    lie_expert_ticket *,lie_expert_optional_outcome *,lie_error *);
/* One bounded pass: drain I/O notifications, collect reads, poll copy/consumer
 * events once, publish complete bundles and fill free staging slots. May make
 * no progress; wait for readiness, never spin. Returns a sticky backend error
 * after failure, but continues collecting stopped I/O for safe retirement. */
lie_status lie_expert_cache_progress(lie_expert_cache *,lie_error *);
int lie_expert_cache_fd(const lie_expert_cache *); /* borrowed I/O eventfd */
/* ready=0 leaves view unchanged. ready=1 borrows stable slot/map loans until
 * retire: no slot/source may be evicted while ANY route/consumer retains it.
 * A successful view is never permission to use a different unordered queue
 * before the completed upload. GPU submission and consumer completion differ. */
lie_status lie_expert_cache_borrow(lie_expert_cache *,lie_expert_ticket,
    uint32_t *ready,lie_expert_view *,lie_error *);
/* Record the actual LAST GPU consumer on its queue. Leases remain pinned until
 * poll proves completion; failed record requires explicit drain. No early free.
 * A borrowed view that was never submitted still retires with an ordered fence. */
lie_status lie_expert_cache_retire(lie_expert_cache *,lie_expert_ticket,uintptr_t queue,lie_error *);
/* Before borrow only; cannot revoke submitted/borrowed data. Shared loads stay
 * live for other requests. Unneeded reads retire, never free/reuse mid-copy. */
lie_status lie_expert_cache_cancel(lie_expert_cache *,lie_expert_ticket,lie_error *);
typedef struct {uint32_t live,ready,borrowed,retiring;} lie_expert_ticket_info;
/* Owner-only metadata query, including after retirement. Same-owner expired
 * generations report live0; foreign/malformed tickets refuse unchanged. No I/O
 * or device polling. Core uses this after recording the last consumer fence. */
lie_status lie_expert_cache_ticket_snapshot(lie_expert_cache *,lie_expert_ticket,
    lie_expert_ticket_info *,lie_error *);
/* Pin/unpin complete bundles using an unborrowed ready SEED ticket. Pinning is
 * atomic after complete validation; unpin is explicit and never revokes leases.
 * Implements the storage primitive for full layers, not model selection/auto
 * layer planning or hotlist discovery. A cold/seed choice belongs to the owner. */
lie_status lie_expert_cache_pin(lie_expert_cache *,lie_expert_ticket,lie_error *);
lie_status lie_expert_cache_unpin(lie_expert_cache *,const uint32_t *keys,uint32_t count,lie_error *);
lie_status lie_expert_cache_snapshot(lie_expert_cache *,lie_expert_cache_info *,lie_error *);
/* Stop new work, cancel unborrowed tickets and queued reads; borrowed views
 * must be retired. Completion still needs progress at actual readiness.
 * drain is an EXPLICIT shutdown fence, not a forward hot-path wait. Requires
 * no borrowed views. Failure retains all uncertain events/buffers and owner.
 * close never waits for a running disk syscall: RESOURCE_LIMIT means wait for
 * the I/O retirement event and retry. Release failures retain exact handles. */
lie_status lie_expert_cache_stop(lie_expert_cache *,lie_error *);
lie_status lie_expert_cache_drain(lie_expert_cache *,lie_error *);
lie_status lie_expert_cache_close(lie_expert_cache **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
