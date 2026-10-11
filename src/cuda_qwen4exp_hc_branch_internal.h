/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_HC_BRANCH_INTERNAL_H
#define LIE_CUDA_QWEN4EXP_HC_BRANCH_INTERNAL_H
#include "lie/cuda_qwen4exp_hc_branch.h"
#include "lie/cuda_qwen4exp_hc_readout.h"
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_qwen4exp_hc_branch_kernel(
    const lie_cuda_qwen4exp_hc_branch_args *,lie_error *);
/* Same-queue write-back plus the following readout's normalization. The
 * readout H/PSS must be the branch outputs; no host reads or waits. */
lie_status lie_cuda_qwen4exp_hc_branch_norm_validate(
    const lie_cuda_qwen4exp_hc_branch_args *,
    const lie_cuda_qwen4exp_hc_readout_args *,lie_error *);
lie_status lie_cuda_qwen4exp_hc_branch_norm_enqueue(
    const lie_cuda_qwen4exp_hc_branch_args *,
    const lie_cuda_qwen4exp_hc_readout_args *,lie_error *);
lie_status lie_cuda_qwen4exp_hc_branch_norm_kernel(
    const lie_cuda_qwen4exp_hc_branch_args *,
    const lie_cuda_qwen4exp_hc_readout_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
