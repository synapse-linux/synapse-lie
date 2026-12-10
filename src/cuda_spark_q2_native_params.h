/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SPARK_Q2_NATIVE_PARAMS_H
#define LIE_CUDA_SPARK_Q2_NATIVE_PARAMS_H
#include "lie/cuda_qwen4exp_q2_experts.h"

#define LIE_CUDA_Q2_PREFILL_TABLE_BYTES UINT64_C(6144)
static inline int lie_spark_q2_native_params_model_eligible(
    const lie_cuda_qwen4exp_expert_args *a) {
    return a && a->rows==2048u && a->grouped_prefill==1u && !a->grouped_decode &&
        a->weight_type==LIE_CUDA_QWEN4EXP_EXPERT_Q2_K &&
        a->physical_k==768u && a->logical_k==640u && a->output_rows==2560u &&
        a->input_stride==640u && a->top_k==11u && a->experts==512u &&
        a->shared_expert_id==512u && a->input_per_route==1u && a->output_bf16==1u &&
        a->packed_weights.data && a->packed_weights.bytes &&
        !((uintptr_t)a->packed_weights.data&15u) && a->x.data &&
        !((uintptr_t)a->x.data&15u) && a->output.data && !((uintptr_t)a->output.data&3u) &&
        !a->shared_weights.data && !a->shared_weights.bytes &&
        !a->route_plan.route_tile && a->route_plan.prefill==1u;
}
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_q2_native_params_prepare(lie_error *);
lie_status lie_cuda_q2_native_params_enqueue(const lie_cuda_qwen4exp_expert_args *,
    uint32_t clear_status,lie_error *);
lie_status lie_cuda_q2_native_params_enqueue_validated(
    const lie_cuda_qwen4exp_expert_args *,const lie_cuda_qwen4exp_expert_sizes *,
    uint32_t clear_status,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
