/* SPDX-License-Identifier: MIT */
#include "cuda_spark_q2_native_params.h"
lie_status lie_cuda_q2_native_params_enqueue(
    const lie_cuda_qwen4exp_expert_args *a,uint32_t clear_status,lie_error *e) {
    if(clear_status>1u)return LIE_INVALID;
    if(!lie_spark_q2_native_params_model_eligible(a))return LIE_UNSUPPORTED;
    lie_cuda_qwen4exp_expert_sizes sizes;
    const lie_status valid=lie_cuda_qwen4exp_expert_validate(a,&sizes,e);
    if(valid!=LIE_OK)return valid;
    if(sizes.grid_output!=20u||sizes.route_plan.tile!=64u)return LIE_UNSUPPORTED;
    return lie_cuda_q2_native_params_enqueue_validated(a,&sizes,clear_status,e);
}
