/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_WEIGHT_ALLOCATOR_H
#define LIE_CUDA_WEIGHT_ALLOCATOR_H
#include "lie/cuda_memory.h"
#include "lie/cuda_weight_ahead.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Creator-held upload borrow precedes dispatch and outlives every callback,
 * packet and cut. All allocations use the shared native cached stream keys,
 * not uncached per-tensor CUDA allocation. Global segment reservation stays
 * charged to the memory parent's pool budget; per-run plans count rounded
 * outstanding allocation requests without double charging shared segments. */
lie_status lie_cuda_weight_allocator(lie_cuda_memory *,lie_cuda_weight_ahead_allocator *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
