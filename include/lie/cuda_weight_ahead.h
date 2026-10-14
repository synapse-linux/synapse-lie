/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_WEIGHT_AHEAD_H
#define LIE_CUDA_WEIGHT_AHEAD_H
#include "lie/weight_ahead.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_weight_ahead lie_cuda_weight_ahead;
/* Numerical resource adapter, independently usable by future model loaders.
 * Callbacks must support foreign preparatory workers and actual side-queue
 * identity. Their bounded allocator must retain the native cached allocation
 * policy; substituting uncached malloc/free does not establish parity.
 * Return allocations even on uncertain failure for checked retirement.
 * retire is same-queue retirement, not proof of global completion; dropped
 * side-queue cuts can be reused only in that same queue. Consumed cuts have
 * already retired on the actual consumer queue before this callback.
 * plan accounts rounded live requests. Shared physical segment reservation
 * is separately admitted/charged to the allocator parent's global pool budget.
 * The allocator parent is borrowed until generic read-ahead and this backend
 * both close; it may not be the creator-only inference allocator by accident. */
typedef struct {
    uint32_t abi_version,struct_bytes;void *context;
    lie_status (*plan)(void *,size_t raw_bytes,uint32_t cuts,uint64_t cut_bytes,uint64_t *,lie_error *);
    lie_status (*allocate)(void *,size_t,void *side_stream,void **,lie_error *);
    lie_status (*retire)(void *,void **,size_t,void *side_stream,lie_error *);
    /* Optional native record_stream. When present, view installs the consumer
     * use and ordered tensor retirement is safe immediately after submission;
     * the shared cached allocator retains actual GPU readers through events. */
    lie_status (*record_stream)(void *,void *,size_t,void *consumer_stream,lie_error *);
} lie_cuda_weight_ahead_allocator;
/* Metadata only; side stream is lazy on first upload. compute_stream is an
 * already-owned original packing stream on the current creator device. */
size_t lie_cuda_weight_ahead_storage(void);
/* Metadata-only allocation size of one original run's retained CUDA packet. */
lie_status lie_cuda_weight_ahead_packet_storage(uint32_t cuts,uint64_t *,lie_error *);
lie_status lie_cuda_weight_ahead_create(void *compute_stream,const lie_cuda_weight_ahead_allocator *,
    uint64_t metadata_budget,lie_cuda_weight_ahead **,lie_error *);
/* Same CUDA flow with a borrowed upload queue from the shared memory owner.
 * It stays pinned through workers/packets and is not destroyed by this backend. */
lie_status lie_cuda_weight_ahead_create_shared(void *compute_stream,void *upload_stream,
    const lie_cuda_weight_ahead_allocator *,uint64_t metadata_budget,lie_cuda_weight_ahead **,lie_error *);
const lie_weight_ahead_backend *lie_cuda_weight_ahead_operations(const lie_cuda_weight_ahead *);
/* Generic read-ahead callbacks/workers must be quiescent and all packets
 * retired. Failure retains this context, its stream and borrowed allocator. */
lie_status lie_cuda_weight_ahead_close(lie_cuda_weight_ahead **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
