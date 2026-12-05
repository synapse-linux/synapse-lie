/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_MOE_PROFILE_INTERNAL_H
#define LIE_CUDA_QWEN4EXP_MOE_PROFILE_INTERNAL_H
#include "lie/cuda_qwen4exp_moe.h"
#include "lie/cuda_qwen4exp_q4_experts.h"
static inline int lie_qwen4exp_moe_q4_profile(const lie_cuda_qwen4exp_moe_args *a) {
    return a && a->gate_experts.type == LIE_GGUF_Q4_K && a->up_experts.type == LIE_GGUF_Q4_K &&
        a->down_experts.type == LIE_GGUF_MXFP4;
}
static inline lie_cuda_qwen4exp_q4_experts_args lie_qwen4exp_moe_q4_experts(const lie_cuda_qwen4exp_moe_args *a) {
    return (lie_cuda_qwen4exp_q4_experts_args){.abi_version = LIE_CUDA_QWEN4EXP_Q4_EXPERTS_ABI,
        .struct_bytes = sizeof(lie_cuda_qwen4exp_q4_experts_args), .rows = a->rows,
        .input_stride = a->input_stride, .output_f32 = a->mode == LIE_CUDA_QMM_DECODE,
        .swiglu_limit = a->swiglu_limit, .stream = a->stream, .gate = a->gate_experts,
        .up = a->up_experts, .down = a->down_experts, .x = a->x, .expert_ids = a->expert_ids,
        .activations = a->routed_activations, .output = a->expert_outputs, .status = a->status};
}
#endif
