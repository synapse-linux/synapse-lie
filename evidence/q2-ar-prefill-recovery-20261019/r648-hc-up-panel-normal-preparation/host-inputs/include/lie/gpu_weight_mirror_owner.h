/* SPDX-License-Identifier: MIT */
#ifndef LIE_GPU_WEIGHT_MIRROR_OWNER_H
#define LIE_GPU_WEIGHT_MIRROR_OWNER_H
#include "lie/gpu_resources.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_GPU_WEIGHT_MIRROR_OWNER_ABI 1u
#define LIE_GPU_WEIGHT_MIRROR_MAX_SLOTS 128u
#define LIE_GPU_WEIGHT_MIRROR_MAX_BORROWS 64u
typedef struct lie_gpu_weight_mirror_owner lie_gpu_weight_mirror_owner;
typedef struct {
    uint32_t abi_version, struct_bytes, slots;
    uint64_t generation, mirror_budget;
    lie_host_allocator allocator;
} lie_gpu_weight_mirror_options;
/* The format policy validates layout/shape before presenting this descriptor.
 * A layout identifies an immutable byte representation, not a precision cast.
 * source_bytes is the actual registered source extent. Alignment is a power of
 * two, at least four. Unknown or incompatible formats allocate nothing. */
typedef struct {
    const void *source;
    size_t source_bytes, mirror_bytes;
    uint64_t generation;
    uint32_t layout, alignment;
} lie_gpu_weight_mirror_source;
typedef struct {
    const void *source, *mirror;
    size_t source_bytes, mirror_bytes;
    uint64_t generation;
    uint32_t layout, alignment;
} lie_gpu_weight_mirror_view;
typedef struct {
    uint64_t generation, ticket;
    const lie_gpu_weight_mirror_owner *owner;
} lie_gpu_weight_mirror_borrow;
typedef struct {
    uint64_t generation, mirror_budget, allocated_bytes, ready_bytes;
    uint64_t pack_calls, reuse_hits, preparation_ns;
    uint32_t slots, ready_slots, borrowers;
    bool sealed, failed, closing, preparation_time_valid;
} lie_gpu_weight_mirror_info;
typedef lie_status (*lie_gpu_weight_mirror_enqueue)(void *,
    const lie_gpu_weight_mirror_source *, void *mirror, void *stream, lie_error *);
/* Creator-thread owner shared by model clients. Takes an empty, compatible
 * child root on success; pins the original root until successful close. Open
 * has no backend calls. Preparation is model-load work, outside capture. */
lie_status lie_gpu_weight_mirror_owner_open(lie_gpu_resources *source_root,
    lie_gpu_resources **mirror_root, const lie_gpu_weight_mirror_options *,
    lie_gpu_weight_mirror_owner **, lie_error *);
/* Publish only after packing AND queue completion. A failed allocation/pack/
 * drain is sticky and stays owned for close-only retry. Repeated preparation
 * requires identical descriptors and never repeats a ready pack. */
lie_status lie_gpu_weight_mirror_prepare(lie_gpu_weight_mirror_owner *, uint32_t,
    const lie_gpu_weight_mirror_source *, lie_gpu_weight_mirror_enqueue, void *,
    lie_gpu_weight_mirror_view *, lie_error *);
lie_status lie_gpu_weight_mirror_seal(lie_gpu_weight_mirror_owner *, lie_error *);
/* Borrow for the whole executor/graph lifetime; drop after graph destruction
 * and all consuming queues retire. Copies of dropped tickets are invalid. */
lie_status lie_gpu_weight_mirror_acquire(lie_gpu_weight_mirror_owner *,
    lie_gpu_weight_mirror_borrow *, lie_error *);
lie_status lie_gpu_weight_mirror_drop(lie_gpu_weight_mirror_owner *,
    lie_gpu_weight_mirror_borrow *, lie_error *);
/* Device-free lookup, no allocation/pack. Operator/regime eligibility belongs
 * to the format policy. An unprepared slot is explicitly unsupported. */
lie_status lie_gpu_weight_mirror_lookup(lie_gpu_weight_mirror_owner *,
    const lie_gpu_weight_mirror_borrow *, uint32_t, const void *source,
    lie_gpu_weight_mirror_view *, lie_error *);
/* Same contract, keyed by the actual original address. Seal builds a bounded
 * sorted index once; forward lookup neither scans/repackages the model nor
 * changes native tensor layouts or their adapter ABI. */
lie_status lie_gpu_weight_mirror_find(lie_gpu_weight_mirror_owner *,
    const lie_gpu_weight_mirror_borrow *, const void *source,
    lie_gpu_weight_mirror_view *, lie_error *);
lie_status lie_gpu_weight_mirror_inspect(lie_gpu_weight_mirror_owner *,
    lie_gpu_weight_mirror_info *, lie_error *);
/* Outstanding borrows refuse close. Failed drain/release retains ownership;
 * successful close frees mirrors before unpinning original weights. */
lie_status lie_gpu_weight_mirror_close(lie_gpu_weight_mirror_owner **, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
