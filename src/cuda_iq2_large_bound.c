/* SPDX-License-Identifier: MIT */
#include "cuda_spark_iq2_large_bound.h"

lie_status lie_cuda_iq2_prefill_prepare(lie_error *error) {
    lie_status status = lie_cuda_iq2_large_bound_prepare(error);
    if (status != LIE_OK) return status;
    return lie_cuda_iq2_small_k32_scale_cache_prepare(error);
}

lie_status lie_cuda_iq2_prefill_enqueue(const lie_cuda_qwen4exp_gate_up_args *args,
    lie_error *error) {
    if (!lie_spark_iq2_header_cache_eligible(args)) return LIE_UNSUPPORTED;
    lie_cuda_qwen4exp_gate_up_sizes sizes;
    lie_status status = lie_cuda_qwen4exp_gate_up_validate(args, &sizes, error);
    if (status != LIE_OK) return status;
    if (sizes.grid_output != 5u || sizes.route_plan.tile != 64u)
        return LIE_UNSUPPORTED;
    status = lie_cuda_iq2_small_k32_scale_cache_small_enqueue(args, &sizes, error);
    /* A failed launch may have enqueued earlier work. Do not retry on the
     * stock route and do not clear a fault already reported by a small leaf. */
    if (status != LIE_OK) return status;
    return lie_cuda_iq2_large_bound_enqueue_validated(args, &sizes, error);
}
