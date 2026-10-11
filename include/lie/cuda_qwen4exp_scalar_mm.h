/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_SCALAR_MM_H
#define LIE_CUDA_QWEN4EXP_SCALAR_MM_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_SCALAR_MM_ABI 1u
typedef struct {
    uint32_t abi_version, struct_bytes;
    uint32_t m, n, k, input_stride, weight_type, output_f32;
    void *stream;
    lie_cuda_span x, weights, output;
} lie_cuda_qwen4exp_scalar_mm_args;
typedef struct {
    uint64_t input_bytes, weight_bytes, output_bytes;
    uint32_t grid_m, grid_n;
} lie_cuda_qwen4exp_scalar_mm_sizes;
lie_status lie_cuda_qwen4exp_scalar_mm_plan(
    const lie_cuda_qwen4exp_scalar_mm_args *, lie_cuda_qwen4exp_scalar_mm_sizes *, lie_error *);
lie_status lie_cuda_qwen4exp_scalar_mm_validate(
    const lie_cuda_qwen4exp_scalar_mm_args *, lie_cuda_qwen4exp_scalar_mm_sizes *, lie_error *);
lie_status lie_cuda_qwen4exp_scalar_mm_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *, lie_error *);

#ifdef __cplusplus
}
#endif
#endif
