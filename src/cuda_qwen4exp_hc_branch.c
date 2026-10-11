/* SPDX-License-Identifier: MIT */
#include "cuda_qwen4exp_hc_branch_internal.h"

lie_status lie_cuda_qwen4exp_hc_branch_enqueue(
    const lie_cuda_qwen4exp_hc_branch_args *a,lie_error *e) {
    lie_cuda_qwen4exp_hc_branch_sizes sizes;
    lie_status s=lie_cuda_qwen4exp_hc_branch_validate(a,&sizes,e);
    if(s!=LIE_OK)return s;
    (void)sizes;
    return lie_cuda_qwen4exp_hc_branch_kernel(a,e);
}

lie_status lie_cuda_qwen4exp_hc_branch_norm_enqueue(
    const lie_cuda_qwen4exp_hc_branch_args *a,
    const lie_cuda_qwen4exp_hc_readout_args *r,lie_error *e) {
    lie_status s=lie_cuda_qwen4exp_hc_branch_norm_validate(a,r,e);
    return s==LIE_OK?lie_cuda_qwen4exp_hc_branch_norm_kernel(a,r,e):s;
}
