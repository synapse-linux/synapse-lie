/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_Q4_EXPERTS_INTERNAL_H
#define LIE_CUDA_QWEN4EXP_Q4_EXPERTS_INTERNAL_H
#include "lie/cuda_qwen4exp_q4_experts.h"
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_qwen4exp_q4_gate_up_kernel(const lie_cuda_qwen4exp_q4_experts_args *, lie_error *);
lie_status lie_cuda_qwen4exp_q4_down_kernel(const lie_cuda_qwen4exp_q4_experts_args *, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
