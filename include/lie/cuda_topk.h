/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_TOPK_H
#define LIE_CUDA_TOPK_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_TOPK_ABI 1u
#define LIE_CUDA_TOPK_MAX_ROWS 16u
typedef struct {uint32_t multiprocessors,registers_per_multiprocessor,max_blocks_per_multiprocessor;} lie_cuda_topk_device;
typedef struct {
    uint32_t rows,columns,k,largest,multiblock,block_threads,items_per_thread;
    uint32_t blocks_per_slice,num_blocks,grid_x,grid_y,grid_z,tensor_dims;
    uint64_t input_bytes,values_bytes,indices_bytes,scratch_bytes;
    uint64_t kth_offset,ks_offset,desired_offset,counts_offset,cumsum_offset;
    uint64_t within_offset,kth_counts_offset;
} lie_cuda_topk_sizes;
typedef struct {
    uint32_t abi_version,struct_bytes,cub_version,num_blocks,blocks_per_slice;
    uint64_t bytes;
} lie_cuda_topk_scan_plan;
typedef struct {
    uint32_t abi_version,struct_bytes,rows,columns,k,largest;
    lie_cuda_topk_device device;
    void *stream;
    lie_cuda_span input,values,indices,scratch,scan_scratch,guard;
    lie_cuda_topk_scan_plan scan;
} lie_cuda_topk_args;
/* Metadata-only original NVIDIA contiguous-F32 unsorted top-k. No CUDA,
 * allocation or payload reads. Maximum16 rows; k is positive and <=columns.
 * Uses original radix single/multi-block selection and hardware attributes.
 * Error leaves output unchanged; TensorIterator 64-bit byte cases refused. */
lie_status lie_cuda_topk_plan(uint32_t,uint32_t,uint32_t,uint32_t,
    const lie_cuda_topk_device *,lie_cuda_topk_sizes *,lie_error *);
lie_status lie_cuda_topk_validate(const lie_cuda_topk_args *,lie_cuda_topk_sizes *,lie_error *);
/* Admission-only SDK temporary-storage query, before inference submission.
 * Multiblock CUB plans bind exact num_blocks/blocks_per_slice and SDK version.
 * Single-block plans require no scan and return a zero plan. Same CUDA device
 * and SDK must own query, spans and execution; no Torch allocation/runtime. */
lie_status lie_cuda_topk_scan_prepare(const lie_cuda_topk_sizes *,void *,lie_cuda_topk_scan_plan *,lie_error *);
/* Enqueues original largest/smallest, sorted=false selection. No allocation,
 * query, readback, worker, completion or accepted State publication. Guard
 * suppresses logits/result accesses; CUB may still read/write private scratch.
 * Retain all loans through retirement, also after partial submission failure.
 * Source translation and HOST fixtures do not qualify SDK/GPU arithmetic. */
lie_status lie_cuda_topk_enqueue(const lie_cuda_topk_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
