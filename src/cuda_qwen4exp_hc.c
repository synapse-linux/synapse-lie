/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_hc.h"
#include "cuda_qwen4exp_hc_internal.h"

lie_status lie_cuda_qwen4exp_hc_grouped_enqueue(
    const lie_cuda_qwen4exp_hc_grouped_args *a, lie_error *e) {
    lie_cuda_qwen4exp_hc_grouped_sizes sizes;
    lie_status st = lie_cuda_qwen4exp_hc_grouped_validate(a, &sizes, e);
    if (st != LIE_OK) return st;
    (void)sizes;
    return lie_cuda_qwen4exp_hc_grouped_kernel(a, e);
}
