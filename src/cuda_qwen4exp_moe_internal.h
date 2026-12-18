/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_MOE_INTERNAL_H
#define LIE_CUDA_QWEN4EXP_MOE_INTERNAL_H
#include "lie/cuda_qwen4exp_moe.h"
#include "cuda_q8_shared_pair.h"
static inline int lie_qwen4exp_moe_shared_pair(const lie_cuda_qwen4exp_moe_args *a) {
    return a->shared_pair_layer && a->rows==LIE_Q8_SHARED_PAIR_M &&
        a->mode==LIE_CUDA_QMM_PREFILL && !a->shared_expert_fused;
}
#if LIE_SPARK_Q8_SHARED_PAIR_PREFILL
lie_status lie_cuda_qwen4exp_weights_shared_pair_enqueue(const lie_cuda_qwen4exp_moe_args *,lie_error *);
#endif
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_qwen4exp_router_shared_gate_enqueue(
    const lie_cuda_qwen4exp_router_args *, lie_error *);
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
