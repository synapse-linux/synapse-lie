/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_HC_INTERNAL_H
#define LIE_CUDA_QWEN4EXP_HC_INTERNAL_H
#include "lie/cuda_qwen4exp_hc.h"
#include "lie/cuda_qwen4exp_hc_readout.h"
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_qwen4exp_hc_grouped_kernel(
    const lie_cuda_qwen4exp_hc_grouped_args *, lie_error *);
/* Same-stream continuation. The consumer skips only its normalization stage. */
lie_status lie_cuda_qwen4exp_hc_grouped_norm_validate(
    const lie_cuda_qwen4exp_hc_grouped_args *,
    const lie_cuda_qwen4exp_hc_readout_args *, lie_error *);
lie_status lie_cuda_qwen4exp_hc_grouped_norm_enqueue(
    const lie_cuda_qwen4exp_hc_grouped_args *,
    const lie_cuda_qwen4exp_hc_readout_args *, lie_error *);
lie_status lie_cuda_qwen4exp_hc_grouped_norm_kernel(
    const lie_cuda_qwen4exp_hc_grouped_args *,
    const lie_cuda_qwen4exp_hc_readout_args *, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
