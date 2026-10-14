/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_TOPK_ORDER_H
#define LIE_CUDA_TOPK_ORDER_H
#include "lie/cuda_topk.h"
#include "lie/cuda_sort.h"
#include "lie/cuda_gather.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_TOPK_ORDER_ABI 1u
typedef struct {
    uint32_t abi_version,struct_bytes,scalar_bytes;
    lie_cuda_topk_args selection;
    lie_cuda_sort_args sort;
    lie_cuda_span gathered_indices;
} lie_cuda_topk_order_args;
typedef struct {
    lie_cuda_topk_sizes selection;
    lie_cuda_sort_sizes sort;
    lie_cuda_gather_sizes gather;
} lie_cuda_topk_order_sizes;
/* All-width original sorted NVIDIA top-k, with additive ABI1 composition.
 * F32/F64 selection and prepared sort have exact matching shape/direction/
 * stream/guard. For k<=4096, sort.values/indices bind selection.values/indices
 * and gathered_indices is empty. For k>4096, sort.input binds selection.values;
 * sort output/permutation, gathered_indices and scratch are separate private
 * loans. Other consumed extents must be disjoint across BOTH components.
 * Metadata/SDK refusal precedes every device submission. No payload reads. */
lie_status lie_cuda_topk_order_validate(const lie_cuda_topk_order_args *,lie_cuda_topk_order_sizes *,lie_error *);
/* Original sorted signed-I64 top-k, including small/medium/backup sort and
 * existing-ID gather/copies. scalar_bytes must be8 and sort.sdk must come from
 * i64_prepare. No F64 cast, reinterpret-as-double or full-key-sort shortcut. */
lie_status lie_cuda_topk_order_i64_validate(const lie_cuda_topk_order_args *,lie_cuda_topk_order_sizes *,lie_error *);
/* Unsorted selection -> original small/medium or backup sort -> original
 * gather of existing top-k IDs -> separate ID copy -> separate value copy.
 * No fusion, full-width logit-sort shortcut, allocation/query/readback/event/
 * worker/wait or accepted State publication. All loans are PRIVATE sampling
 * workspace through retirement, also after failure. CUB and final D2D copies
 * can access those loans after nonzero guard; output atomicity is not promised. */
lie_status lie_cuda_topk_order_enqueue(const lie_cuda_topk_order_args *,lie_error *);
lie_status lie_cuda_topk_order_i64_enqueue(const lie_cuda_topk_order_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
