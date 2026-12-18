/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_Q4_EXPERTS_INTERNAL_H
#define LIE_CUDA_QWEN4EXP_Q4_EXPERTS_INTERNAL_H
#include "lie/cuda_qwen4exp_q4_experts.h"
#include "lie/cuda_experts.h"
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_qwen4exp_q4_gate_up_kernel(const lie_cuda_qwen4exp_q4_experts_args *,
    bool aligned_words, lie_error *);
lie_status lie_cuda_qwen4exp_q4_down_kernel(const lie_cuda_qwen4exp_q4_experts_args *, lie_error *);
lie_status lie_cuda_qwen4exp_q4_decode_c1_kernels(const lie_cuda_qwen4exp_q4_experts_args *, lie_error *);
lie_status lie_cuda_qwen4exp_q4_experts_enqueue_decode_c1(const lie_cuda_qwen4exp_q4_experts_args *, lie_error *);
typedef enum {
    LIE_CUDA_Q4_GATE_UP_SINGLE,
    LIE_CUDA_Q4_GATE_UP_PAIRED,
    LIE_CUDA_Q4_GATE_UP_PAIRED_WORDS
} lie_cuda_q4_gate_up_variant;
lie_status lie_cuda_qwen4exp_q4_gate_up_grouped_kernel(const lie_cuda_qwen4exp_q4_experts_args *,
    const lie_cuda_expert_plan *, uint32_t max_items, lie_cuda_q4_gate_up_variant, lie_error *);
typedef enum {
    LIE_CUDA_Q4_DOWN_SINGLE,
    LIE_CUDA_Q4_DOWN_PAIRED,
    LIE_CUDA_Q4_DOWN_MMA
} lie_cuda_q4_down_variant;
lie_status lie_cuda_qwen4exp_q4_down_grouped_kernel(const lie_cuda_qwen4exp_q4_experts_args *,
    const lie_cuda_expert_plan *, uint32_t max_items, lie_cuda_q4_down_variant, lie_error *);
/* The caller has validated the route loans and enqueued their plan on this stream. */
lie_status lie_cuda_qwen4exp_q4_experts_enqueue_grouped(const lie_cuda_qwen4exp_q4_experts_args *,
    const lie_cuda_expert_plan *, uint32_t max_items, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
