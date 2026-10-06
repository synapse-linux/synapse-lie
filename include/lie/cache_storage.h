/* SPDX-License-Identifier: MIT */
#ifndef LIE_CACHE_STORAGE_H
#define LIE_CACHE_STORAGE_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CACHE_STORAGE_ABI 1u
#define LIE_CACHE_STORAGE_PLANES 32u
typedef struct lie_cache_storage lie_cache_storage;
typedef struct { void *data;uint64_t bytes; } lie_cache_buffer;
/* block_rows: one element for every ceil(capacity/block_rows) rows; zero means
 * one fixed zero-initialized element which is never copied on resize.
 * Consecutive planes with equal group are allocated/zeroed together, then
 * copied together. Groups must start at0 and increase by1. retire_rank is a
 * permutation from0 to group size-1; completed old planes retire in that order.
 * Initialization visits all layers of a group before the next group; relocation
 * visits all groups of a layer before the next layer. This represents
 * KV planes, index rows and pools without model/backend types in the core. */
typedef struct { uint32_t element_bytes,block_rows,group,retire_rank; } lie_cache_plane;
typedef struct {
    uint32_t abi_version,struct_bytes,layers,planes,limit,initial,step;
    uint64_t budget_bytes;
} lie_cache_storage_options;
typedef struct {
    uint64_t current_bytes,target_bytes,layer_bytes,admitted_peak_bytes,metadata_bytes;
    uint32_t current_positions,target_positions;
} lie_cache_storage_plan;
typedef enum { LIE_CACHE_STORAGE_INITIALIZING,LIE_CACHE_STORAGE_READY,LIE_CACHE_STORAGE_RESIZING,LIE_CACHE_STORAGE_FAILED } lie_cache_storage_phase;
typedef struct {
    lie_cache_storage_phase phase;
    uint32_t positions,limit,target,keep,layer,group,holds;
    uint64_t version,live_bytes,observed_peak_bytes,admitted_peak_bytes;
} lie_cache_storage_status;
/* All callbacks run on the creator thread. zero/copy/fence submit to one
 * backend-owned stream; poll is nonblocking. A successful fence covers every
 * preceding copy/zero. release only runs after its source loan has completed.
 * Failure may leave an allocated output pointer: the core retains it for close.
 * drain must cover all submitted work even after a failed fence. On successful
 * release that allocation is retired; failed release retains ownership.
 * Backend context/stream/event/wake are borrowed until checked close. No worker
 * or completion thread is created here. No callback performs model forward. */
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_status (*allocate)(void *,uint64_t,void **,lie_error *);
    lie_status (*zero)(void *,lie_cache_buffer,lie_error *);
    lie_status (*copy)(void *,lie_cache_buffer,lie_cache_buffer,uint64_t,lie_error *);
    lie_status (*fence)(void *,lie_error *);
    lie_status (*poll)(void *,uint32_t *,lie_error *);
    lie_status (*drain)(void *,lie_error *);
    lie_status (*release)(void *,lie_cache_buffer,lie_error *);
} lie_cache_storage_ops;
/* Additive stream-ordered mode. Successful allocate/zero/copy/retire callbacks
 * enqueue on the SAME backend queue. retire relinquishes a pointer only for
 * later queue work: it must preserve every preceding reader until execution,
 * and may reuse its storage only in that queue's ordered future. On failure it
 * must retain the allocation. Submission callbacks do not wait for device
 * completion; drain explicitly completes queued work at checked retirement.
 * READY/borrow in this mode mean fully submitted, addressable by subsequent
 * work on this queue; they do not authorize unordered HOST/other-queue reads.
 * live/peak count owned payload, not backend pool/retirement physical memory.
 * drain covers all enqueued work, including retirement. close drains both
 * before and after retiring owned buffers; a failed drain retains the handle.
 * The completion-fenced ABI1 ops/create contract remains unchanged. */
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_status (*allocate)(void *,uint64_t,void **,lie_error *);
    lie_status (*zero)(void *,lie_cache_buffer,lie_error *);
    lie_status (*copy)(void *,lie_cache_buffer,lie_cache_buffer,uint64_t,lie_error *);
    lie_status (*drain)(void *,lie_error *);
    lie_status (*retire)(void *,lie_cache_buffer,lie_error *);
} lie_cache_storage_ordered_ops;
/* Pure metadata. Growth is min(limit,ceil(needed/step)*step), with no work if
 * needed<=current. target>=keep is mandatory for an explicit shrink. Peak
 * admission is max(current total,target total)+one new layer, matching the
 * original conservative per-layer growth gate. All sums/products are checked;
 * failures leave output unchanged. No backend or payload is touched. */
lie_status lie_cache_storage_layout(const lie_cache_storage_options *,const lie_cache_plane *,uint32_t current,uint32_t target,uint32_t keep,lie_cache_storage_plan *,lie_error *);
lie_status lie_cache_storage_growth(const lie_cache_storage_options *,const lie_cache_plane *,uint32_t current,uint32_t needed,uint32_t keep,lie_cache_storage_plan *,lie_error *);
/* Metadata-only creation, with budget admission before allocation/callbacks.
 * Initial positions=min(initial,limit). step drives initialization/resize,
 * one group per invocation, retaining old allocations until copies complete.
 * This is byte-storage ownership, never CPU numerical/model execution. */
lie_status lie_cache_storage_create(const lie_cache_storage_options *,const lie_cache_plane *,const lie_cache_storage_ops *,void *,lie_cache_storage **,lie_error *);
/* Same geometry/growth/group/prefix/version/creator ownership as create. step
 * submits and retires one group without a fence/poll or a device wait, matching
 * an allocator that guarantees same-queue deferred reclamation. The caller's
 * backend must provide that guarantee; completion-only release is unsuitable. */
lie_status lie_cache_storage_create_ordered(const lie_cache_storage_options *,const lie_cache_plane *,const lie_cache_storage_ordered_ops *,void *,lie_cache_storage **,lie_error *);
/* Additive partitioned initialization. Nonzero partition layer counts must
 * sum to options.layers. Each partition initializes all its layers group by
 * group, then the next partition. Resize still visits complete layers in
 * their original order. Counts are validated/copied before any callback;
 * their input loan ends at return. Existing constructor is one partition. */
lie_status lie_cache_storage_create_ordered_partitioned(const lie_cache_storage_options *,const lie_cache_plane *,const uint32_t *partition_layers,uint32_t partitions,const lie_cache_storage_ordered_ops *,void *,lie_cache_storage **,lie_error *);
lie_status lie_cache_storage_step(lie_cache_storage *,uint32_t *done,lie_error *);
lie_status lie_cache_storage_snapshot(lie_cache_storage *,lie_cache_storage_status *,lie_error *);
/* READY and no holds. Resize never advances a model's accepted frontier.
 * A successful complete resize publishes positions/version once, including
 * explicit same-size resize; ensure no-op preserves both, as in State.ensure.
 * No new borrowed cache view is available during resize/partial failure. */
lie_status lie_cache_storage_resize(lie_cache_storage *,uint32_t positions,uint32_t keep,lie_error *);
lie_status lie_cache_storage_ensure(lie_cache_storage *,uint32_t needed,uint32_t keep,lie_error *);
/* Additive independent accepted frontiers, one per storage layer. count must
 * equal options.layers. Each frontier must fit current and target extents.
 * Inputs are validated/copied before accepting resize; input loans end on
 * return. status.keep reports their maximum. A no-op ensure changes no state.
 * Zero-frontier auxiliary layers submit no prefix copy. Old functions apply
 * the same frontier to every layer and retain their public ABI1 layouts. */
lie_status lie_cache_storage_resize_layers(lie_cache_storage *,uint32_t positions,const uint32_t *keep,uint32_t count,lie_error *);
lie_status lie_cache_storage_ensure_layers(lie_cache_storage *,uint32_t needed,const uint32_t *keep,uint32_t count,lie_error *);
lie_status lie_cache_storage_borrow(lie_cache_storage *,uint32_t layer,uint32_t plane,lie_cache_buffer *,lie_error *);
lie_status lie_cache_storage_hold(lie_cache_storage *,lie_error *);
lie_status lie_cache_storage_release(lie_cache_storage *,lie_error *);
/* Cancellation poisons a pending resize and retains every current/new buffer;
 * it never publishes partial capacity, version or a model frontier. */
lie_status lie_cache_storage_cancel(lie_cache_storage *,lie_error *);
/* READY/FAILED without holds; drain before freeing any current/new allocation.
 * Drain/free failure retains the creator-owned handle for another close. */
lie_status lie_cache_storage_close(lie_cache_storage **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
