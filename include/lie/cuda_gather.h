/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_GATHER_H
#define LIE_CUDA_GATHER_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_GATHER_ABI 1u
typedef struct {
    uint32_t rows,source_columns,columns,dimensions,block_threads,thread_work,grid_x;
    uint64_t elements,input_bytes,index_bytes,output_bytes;
    int64_t shape[2],strides[3][2];
} lie_cuda_gather_sizes;
typedef struct {
    uint32_t abi_version,struct_bytes,rows,source_columns,columns;
    void *stream;
    lie_cuda_span input,indices,output,guard;
} lie_cuda_gather_args;
/* Original NVIDIA last-dimension gather of contiguous I64 rows, with I64
 * indices and private contiguous output. TensorIterator operand order,
 * restriding, dimension reorder/coalescing, byte offsets and128x8 launch are
 * retained. Singleton dimensions are supported. This scope cannot select the
 * original first-dimension vectorized fast path; 64-bit iterator cases refuse.
 * Metadata only, no allocation/payload read; refusal leaves sizes unchanged. */
lie_status lie_cuda_gather_i64_plan(uint32_t,uint32_t,uint32_t,lie_cuda_gather_sizes *,lie_error *);
lie_status lie_cuda_gather_i64_validate(const lie_cuda_gather_args *,lie_cuda_gather_sizes *,lie_error *);
/* One original scatter/gather kernel, with a uniform immutable U32 guard.
 * Index range is checked by the original device assertion, without HOST
 * readback. No allocation, query, event, worker, wait or State publication.
 * All loans remain owned until retirement, including partial failure. */
lie_status lie_cuda_gather_i64_enqueue(const lie_cuda_gather_args *,lie_error *);
/* Same original last-dimension scatter/gather, instantiated for opaque BF16
 * bytes. I64 indices remain I64; gather precedes the separate F32 cast. */
lie_status lie_cuda_gather_bf16_plan(uint32_t,uint32_t,uint32_t,lie_cuda_gather_sizes *,lie_error *);
lie_status lie_cuda_gather_bf16_validate(const lie_cuda_gather_args *,lie_cuda_gather_sizes *,lie_error *);
lie_status lie_cuda_gather_bf16_enqueue(const lie_cuda_gather_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
