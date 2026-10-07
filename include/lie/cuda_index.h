/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_INDEX_H
#define LIE_CUDA_INDEX_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    uint32_t abi_version,struct_bytes,columns,elements;
    void *stream;
    lie_cuda_span input,indices,output,guard;
} lie_cuda_index_args;
typedef struct {
    uint32_t columns,elements,block_threads,thread_work,grid_x;
    uint64_t input_bytes,index_bytes,output_bytes;
} lie_cuda_index_sizes;
/* Original IndexKernel I64 vector advanced indexing, including negative
 * indices. One contiguous index vector coalesces to one iterator dimension;
 * the original vectorized slice path needs two and is ineligible. Original
 * 128x4 elementwise launch and opaque8 copy remain. Metadata only. */
lie_status lie_cuda_index_i64_plan(uint32_t,uint32_t,lie_cuda_index_sizes *,lie_error *);
lie_status lie_cuda_index_i64_validate(const lie_cuda_index_args *,lie_cuda_index_sizes *,lie_error *);
lie_status lie_cuda_index_i64_enqueue(const lie_cuda_index_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
