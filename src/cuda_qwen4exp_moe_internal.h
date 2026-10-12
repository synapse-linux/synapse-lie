/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_MOE_INTERNAL_H
#define LIE_CUDA_QWEN4EXP_MOE_INTERNAL_H
#include "lie/cuda_qwen4exp_moe.h"
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_qwen4exp_moe_swiglu_enqueue(
    lie_cuda_span gate, lie_cuda_span up, lie_cuda_span output,
    uint32_t rows, uint32_t width, float limit, void *stream, lie_error *);
lie_status lie_cuda_qwen4exp_moe_pack_shared_enqueue(
    lie_cuda_span shared, lie_cuda_span expert_outputs,
    uint32_t rows, uint32_t output_f32, void *stream, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
