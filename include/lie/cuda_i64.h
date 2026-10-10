/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_I64_H
#define LIE_CUDA_I64_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
enum {LIE_CUDA_I64_ARANGE,LIE_CUDA_I64_ADD_SCALAR};
typedef struct {
    uint32_t abi_version,struct_bytes,op,count;
    int64_t scalar;
    void *stream;
    lie_cuda_span input,output,guard;
} lie_cuda_i64_args;
typedef struct {
    uint32_t block_threads,thread_work,vector_size,grid_x;
    uint64_t input_bytes,output_bytes;
} lie_cuda_i64_sizes;
/* Shared original CUDA I64 operations, independent of a model or client.
 * ARANGE emits [0,count) with the original NVIDIA64x1 RangeFactories kernel.
 * ADD_SCALAR uses the original wrapped CPU scalar / AUnaryFunctor ufunc add,
 * vectorized128x8 or unrolled128x4. Each call is a distinct allocation-free
 * submission on the borrowed queue, with an immutable uniform U32 guard.
 * No CPU payload, implicit wait/event, fusion or publication. Scalar must be
 * zero for ARANGE; an unused input must be empty. Inputs/output/guard disjoint.
 * These bodies and their SDK/numerical acceptance remain source-only. */
lie_status lie_cuda_i64_plan(const lie_cuda_i64_args *,lie_cuda_i64_sizes *,lie_error *);
lie_status lie_cuda_i64_validate(const lie_cuda_i64_args *,lie_cuda_i64_sizes *,lie_error *);
lie_status lie_cuda_i64_enqueue(const lie_cuda_i64_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
