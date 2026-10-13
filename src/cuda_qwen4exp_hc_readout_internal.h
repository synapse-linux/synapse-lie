/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_HC_READOUT_INTERNAL_H
#define LIE_CUDA_QWEN4EXP_HC_READOUT_INTERNAL_H
#include "lie/cuda_qwen4exp_hc_readout.h"
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_qwen4exp_hc_readout_normed_kernel(
    const lie_cuda_qwen4exp_hc_readout_args *, lie_error *);
lie_status lie_cuda_qwen4exp_hc_readout_act_kernel(
    const lie_cuda_qwen4exp_hc_readout_args *, lie_error *);
lie_status lie_cuda_qwen4exp_hc_readout_mix_kernel(
    const lie_cuda_qwen4exp_hc_readout_args *, lie_error *);
lie_status lie_cuda_qwen4exp_hc_q8_upmix_kernel(
    const lie_cuda_qwen4exp_hc_readout_args *, lie_error *);
lie_status lie_cuda_qwen4exp_hc_f16_upmix_kernel(
    const lie_cuda_qwen4exp_hc_readout_args *, lie_error *);
lie_status lie_cuda_qwen4exp_hc_ds4_upmix_kernel(
    const lie_cuda_qwen4exp_hc_readout_args *, lie_error *);
lie_status lie_cuda_qwen4exp_hc_ds4_prefill_kernel(
    const lie_cuda_qwen4exp_hc_readout_args *, lie_error *);
/* Internal continuation after the same-queue fused write/norm producer. */
lie_status lie_cuda_qwen4exp_hc_readout_from_norm_enqueue(
    const lie_cuda_qwen4exp_hc_readout_args *, lie_error *);
lie_status lie_cuda_qwen4exp_hc_fused_norm_down(
    const lie_cuda_qwen4exp_hc_readout_args *, lie_error *);
lie_status lie_cuda_qwen4exp_hc_fused_up_mix(
    const lie_cuda_qwen4exp_hc_readout_args *, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
