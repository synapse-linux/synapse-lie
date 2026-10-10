/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_POINTWISE_H
#define LIE_CUDA_POINTWISE_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_POINTWISE_ABI 1u
enum {LIE_POINT_BF16_F32=0,LIE_POINT_F32_F64=1,LIE_POINT_DIV_F64_SCALAR=2,
    LIE_POINT_SUB_F64_ROW=3,LIE_POINT_EXP_F64=4,LIE_POINT_MUL_F64_SCALAR=5,
    LIE_POINT_FLOOR_F64=6,LIE_POINT_F64_I64=7,LIE_POINT_ADD_I64_SCALAR=8,
    LIE_POINT_I64_F32=9,LIE_POINT_FILL_I64=10,LIE_POINT_FILL_F64=11};
enum {LIE_POINT_VECTOR=0,LIE_POINT_UNROLLED=1,LIE_POINT_LEGACY=2};
typedef struct {
    uint32_t abi_version,struct_bytes,op,rows,columns;
    double scalar;
    int64_t integer;
    void *stream;
    lie_cuda_span input,other,output,guard;
} lie_cuda_pointwise_args;
typedef struct {
    uint32_t op,rows,columns,input_scalar_bytes,output_scalar_bytes,arity;
    uint32_t kind,block_threads,thread_work,vector_size,dimensions,grid_x,needs_cast;
    uint64_t elements,input_bytes,other_bytes,output_bytes;
    int64_t shape[2],strides[3][2];
    double scalar;
    int64_t integer;
} lie_cuda_pointwise_sizes;
/* Original NVIDIA CUDALoops dispatch for the sampling path, including dynamic
 * cast128x4, contiguous vector128x8 (or unrolled128x4 at vec1), and original
 * broadcast byte-offset128x2. Vector width follows ACTUAL span addresses.
 * DIV lifts original HOST double reciprocal to GPU multiplication; scalar
 * must be finite/nonzero. SUB retains original ufunc add(...,alpha=-1).
 * Positive contiguous rows/columns within original32-bit byte indexing only.
 * Metadata planning reads no payload/allocates nothing; refusal is atomic. */
lie_status lie_cuda_pointwise_plan(const lie_cuda_pointwise_args *,lie_cuda_pointwise_sizes *,lie_error *);
lie_status lie_cuda_pointwise_validate(const lie_cuda_pointwise_args *,lie_cuda_pointwise_sizes *,lie_error *);
/* One original kernel with an immutable U32 uniform guard. All used loans are
 * disjoint/private; unused inputs empty. No allocation/query/readback/event/
 * worker/wait or State publication. Retain loans through caller retirement. */
lie_status lie_cuda_pointwise_enqueue(const lie_cuda_pointwise_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
