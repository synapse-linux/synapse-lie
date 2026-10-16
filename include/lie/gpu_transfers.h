/* SPDX-License-Identifier: MIT */
#ifndef LIE_GPU_TRANSFERS_H
#define LIE_GPU_TRANSFERS_H
#include "lie/gpu_resources.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_GPU_TRANSFERS_ABI 1u
typedef struct lie_gpu_transfers lie_gpu_transfers;
typedef enum {LIE_GPU_UPLOAD, LIE_GPU_READBACK} lie_gpu_transfer_direction;
typedef struct {
    void *context;
    lie_status (*copy)(void *, void *, const void *, size_t,
        lie_gpu_transfer_direction, void *stream, lie_error *);
    lie_status (*drain)(void *, void *stream, lie_error *);
} lie_gpu_transfer_operations;
typedef struct {
    uint32_t abi_version, struct_bytes;
    size_t staging_budget; /* Zero preserves unbounded host staging admission. */
    lie_host_allocator allocator;
} lie_gpu_transfer_options;
typedef struct {
    size_t staging_bytes, staging_buffers;
    void *stream;
    bool pending, failed;
} lie_gpu_transfer_info;
/* Creator-thread CPU owner; open does not call the backend. All staging has
 * malloc/max_align_t alignment. A partial copy/drain failure retains storage. */
lie_status lie_gpu_transfers_open(void *stream, const lie_gpu_transfer_operations *,
    const lie_gpu_transfer_options *, lie_gpu_transfers **, lie_error *);
lie_status lie_gpu_transfers_stage(lie_gpu_transfers *, size_t, void **, lie_error *);
/* Release only after a successful drain. Other staged buffers stay owned. */
lie_status lie_gpu_transfers_release(lie_gpu_transfers *, void *, lie_error *);
/* READBACK destinations must be staged here. UPLOAD can borrow mapped model
 * storage; its caller must keep it alive through successful queue retirement.
 * Staged spans are bounds-checked. Set pending before calling the backend. */
lie_status lie_gpu_transfers_copy(lie_gpu_transfers *, void *, const void *, size_t,
    lie_gpu_transfer_direction, lie_error *);
lie_status lie_gpu_transfers_drain(lie_gpu_transfers *, lie_error *);
/* Joint retirement uses the concrete resource-owner drain as the transfer
 * completion proof. If that resource owner was already drained, a new pending
 * transfer still needs its own drain. No stale proof suppresses new work. */
lie_status lie_gpu_transfers_prepare_release(lie_gpu_transfers *,
    lie_gpu_resources *, lie_error *);
lie_status lie_gpu_transfers_inspect(lie_gpu_transfers *, lie_gpu_transfer_info *, lie_error *);
lie_status lie_gpu_transfers_close(lie_gpu_transfers **, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
