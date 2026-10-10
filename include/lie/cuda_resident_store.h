/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_RESIDENT_STORE_H
#define LIE_CUDA_RESIDENT_STORE_H
#include "lie/cuda_weight_source.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_resident_store lie_cuda_resident_store;
typedef struct {
    uint32_t slots,live_arrays,capacity,failed;
    uint64_t bytes,budget;
} lie_cuda_resident_store_state;
/* Creator-owned persistent GPU array registry over the shared CUDA memory
 * queue. The memory parent and original model source remain external. No
 * HTTP, benchmark or model-specific layout is stored here. */
lie_status lie_cuda_resident_store_create(lie_cuda_memory *,uint32_t capacity,
    uint64_t budget,lie_cuda_resident_store **,lie_error *);
/* These three callbacks match a model preparer's resident allocator/take/
 * adopt signatures. Successful transfers remove the source/temporary loan
 * and retain one array until checked store close. */
lie_status lie_cuda_resident_allocate(void *,uint64_t,lie_cuda_span *,lie_error *);
lie_status lie_cuda_resident_take(void *,lie_cuda_weight_tensor **,lie_cuda_span *,lie_error *);
lie_status lie_cuda_resident_adopt(void *,lie_cuda_span *,lie_error *);
lie_status lie_cuda_resident_store_snapshot(lie_cuda_resident_store *,
    lie_cuda_resident_store_state *,lie_error *);
/* Immutable creator-only borrowed compute queue; store remains pinned. */
void *lie_cuda_resident_store_stream(const lie_cuda_resident_store *);
/* Caller first retires all model/Reader/forward borrowers. Close drains the
 * creator queue, retires each array and drains again before unpinning memory.
 * Any failed drain/free keeps the exact arrays and handle for checked retry.
 * Snapshot slots include attempted acquisitions; live_arrays counts retained
 * nonnull GPU pointers. */
lie_status lie_cuda_resident_store_close(lie_cuda_resident_store **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
