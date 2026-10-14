/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_BF16_MM_H
#define LIE_CUDA_QWEN_BF16_MM_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_QWEN_BF16_MM_ABI 1u
/* TensorFold qwen4_exp/cuda/bf16.py::_b16mm/_reduce. X is BF16 [M,K]
 * with row stride input_stride; W is contiguous BF16 [N,K]. A zero split_k
 * selects the original shape-only policy. Output is contiguous [M,N];
 * partials holds F32 [SK,M,N] only when the selected SK exceeds one.
 * The caller owns stream and loans until actual GPU retirement. */
typedef struct {
    uint32_t abi_version,struct_bytes,m,n,k,input_stride,split_k,output_f32;
    void *stream;
    lie_cuda_span x,weights,output,partials;
} lie_cuda_qwen_bf16_mm_args;
typedef struct {
    uint32_t split_k,block_m,block_n,block_k,grid_m,grid_n;
    uint64_t input_bytes,weight_bytes,output_bytes,partial_bytes;
} lie_cuda_qwen_bf16_mm_sizes;
/* Metadata-only planning/validation: no allocation, payload or SDK calls. */
lie_status lie_cuda_qwen_bf16_mm_plan(const lie_cuda_qwen_bf16_mm_args *,lie_cuda_qwen_bf16_mm_sizes *,lie_error *);
lie_status lie_cuda_qwen_bf16_mm_validate(const lie_cuda_qwen_bf16_mm_args *,lie_cuda_qwen_bf16_mm_sizes *,lie_error *);
/* Enqueue the original block ordering and, when SK>1, a separate ordered
 * F32 slice reduction. Success is submission, never completion. */
lie_status lie_cuda_qwen_bf16_mm_enqueue(const lie_cuda_qwen_bf16_mm_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
