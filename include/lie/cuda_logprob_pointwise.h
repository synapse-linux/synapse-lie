/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_LOGPROB_POINTWISE_H
#define LIE_CUDA_LOGPROB_POINTWISE_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_LOGPROB_POINTWISE_ABI 1u
enum {LIE_LPOINT_BF16_F32,LIE_LPOINT_I32_I64,LIE_LPOINT_F32_EQ_ZERO,LIE_LPOINT_I64_LT_ZERO,
    LIE_LPOINT_I64_NOT,LIE_LPOINT_I64_XOR_SIGN,LIE_LPOINT_WHERE_I64,LIE_LPOINT_I64_SUB_SIGN,
    LIE_LPOINT_I64_REVERSE_IDS,LIE_LPOINT_I64_SHIFT32,LIE_LPOINT_I64_OR_COLUMNS,
    LIE_LPOINT_F32_SUB_ROWS,LIE_LPOINT_FILL_ZERO_I64,LIE_LPOINT_ARANGE_I64,
    /* Original .float() checkpoint-scalar casts, using the same Copy.cu
     * and CUDALoops128x4 path as BF16_F32. F32 already aliases its source. */
    LIE_LPOINT_F16_F32,LIE_LPOINT_F64_F32,LIE_LPOINT_U8_F32,LIE_LPOINT_I8_F32,
    LIE_LPOINT_U16_F32,LIE_LPOINT_I16_F32,LIE_LPOINT_U32_F32,LIE_LPOINT_I32_F32,
    LIE_LPOINT_U64_F32,LIE_LPOINT_I64_F32,LIE_LPOINT_BOOL_F32,
    LIE_LPOINT_F8_E4M3_F32};
enum {LIE_LPOINT_CONTIGUOUS,LIE_LPOINT_ROWS,LIE_LPOINT_COLUMNS,LIE_LPOINT_SCALAR};
enum {LIE_LPOINT_VECTOR,LIE_LPOINT_UNROLLED,LIE_LPOINT_LEGACY,LIE_LPOINT_RANGE};
typedef struct {
    uint32_t abi_version,struct_bytes,op,rows,columns,broadcast[3];
    void *stream;
    lie_cuda_span inputs[3],output,guard;
} lie_cuda_logprob_pointwise_args;
typedef struct {
    uint32_t op,rows,columns,arity,scalar_bytes[4],kind,block_threads,thread_work,vector_size,dimensions,grid_x,needs_cast;
    uint64_t elements,bytes[4];
    int64_t shape[2],strides[4][2];
} lie_cuda_logprob_pointwise_sizes;
/* One separate ORIGINAL PyTorch9186a08b2c operation per call. The I32 input is
 * the original F32.view(I32), not a numerical cast. WHERE uses original opaque
 *64-bit data with BOOL condition and an explicit DEVICE scalar when selected.
 * OR broadcasts original token-id columns; F32 SUB broadcasts original LSE
 * rows and uses ufunc add(alpha=-1). No fused keys, CPU numerical path, custom
 * reduction, allocation, wait/event/worker or State publication. SM121 original
 * CUDALoops vector cap4, result-size/alignment decisions, cast128x4,
 * broadcast128x2 and original arange64x1 are preserved. */
lie_status lie_cuda_logprob_pointwise_plan(const lie_cuda_logprob_pointwise_args *,lie_cuda_logprob_pointwise_sizes *,lie_error *);
lie_status lie_cuda_logprob_pointwise_validate(const lie_cuda_logprob_pointwise_args *,lie_cuda_logprob_pointwise_sizes *,lie_error *);
/* Same borrowed queue and immutable uniform U32 guard. Outputs/guard disjoint
 * from all inputs; read-only inputs may alias. Retain loans until retirement.
 * Planning/validation are metadata only; refusal leaves sizes unchanged. */
lie_status lie_cuda_logprob_pointwise_enqueue(const lie_cuda_logprob_pointwise_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
