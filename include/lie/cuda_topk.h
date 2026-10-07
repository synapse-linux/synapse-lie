/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_TOPK_H
#define LIE_CUDA_TOPK_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_TOPK_ABI 1u
#define LIE_CUDA_TOPK_MAX_ROWS 65535u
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
typedef struct {
    uint32_t rows,k,sort_size,block_threads,items_per_thread,grid_x,grid_y,grid_z;
    int32_t key_dims,value_dims;
} lie_cuda_topk_sort_sizes;
/* Original MediumRadixSort geometry only:129..4096 contiguous candidates. */
lie_status lie_cuda_topk_sort_plan(uint32_t,uint32_t,lie_cuda_topk_sort_sizes *,lie_error *);
/* Metadata-only original NVIDIA contiguous-F32 unsorted top-k. No CUDA,
 * allocation or payload reads. Maximum65535 rows; k is positive and <=columns.
 * Uses original radix single/multi-block selection and hardware attributes.
 * Error leaves output unchanged; TensorIterator 64-bit byte cases refused. */
lie_status lie_cuda_topk_plan(uint32_t,uint32_t,uint32_t,uint32_t,
    const lie_cuda_topk_device *,lie_cuda_topk_sizes *,lie_error *);
lie_status lie_cuda_topk_validate(const lie_cuda_topk_args *,lie_cuda_topk_sizes *,lie_error *);
/* Additive F64 entries retain the public ABI1 layouts. Input/values/kth and
 * radix desires are eight bytes, ranks/counts retain their original widths.
 * Use the matching plan/validate/enqueue entry consistently. These are still
 * sorted=false primitives; nucleus needs the separate original result sort.
 * F64 multiblock selection retains eight radix passes, never casts to F32. */
lie_status lie_cuda_topk_f64_plan(uint32_t,uint32_t,uint32_t,uint32_t,
    const lie_cuda_topk_device *,lie_cuda_topk_sizes *,lie_error *);
lie_status lie_cuda_topk_f64_validate(const lie_cuda_topk_args *,lie_cuda_topk_sizes *,lie_error *);
/* Additive signed-I64 selection for original logprob composite keys. Uses
 * original integer radix conversion and eight passes, never an F64 cast.
 * ABI1 storage geometry is eight bytes; the matching entry establishes dtype. */
lie_status lie_cuda_topk_i64_plan(uint32_t,uint32_t,uint32_t,uint32_t,
    const lie_cuda_topk_device *,lie_cuda_topk_sizes *,lie_error *);
lie_status lie_cuda_topk_i64_validate(const lie_cuda_topk_args *,lie_cuda_topk_sizes *,lie_error *);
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
lie_status lie_cuda_topk_f64_enqueue(const lie_cuda_topk_args *,lie_error *);
lie_status lie_cuda_topk_i64_enqueue(const lie_cuda_topk_args *,lie_error *);
/* Original inplace CUB MediumRadixSort following selection, with no extra
 * loans/query/allocation. Currently129..4096 candidates; smaller bitonic/warp
 * and whole-shard large sorts are not substituted. Refusal submits nothing.
 * Generic F32/F64 numerical components; preserve loans through retirement. */
lie_status lie_cuda_topk_sorted_enqueue(const lie_cuda_topk_args *,lie_error *);
lie_status lie_cuda_topk_f64_sorted_enqueue(const lie_cuda_topk_args *,lie_error *);
lie_status lie_cuda_topk_i64_sorted_enqueue(const lie_cuda_topk_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
