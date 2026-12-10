/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SPARK_IQ2_HEADER_CACHE_H
#define LIE_CUDA_SPARK_IQ2_HEADER_CACHE_H
#include "lie/cuda_qwen4exp_q2_experts.h"
/* The measured envelope is a complete native2048 prefill. Partial prefill,
 * decode, expanded packing and fused Q8 shared experts keep the parent.
 * This predicate selects a route; the numerical entry still validates spans. */
static inline int lie_spark_iq2_header_cache_eligible(
    const lie_cuda_qwen4exp_gate_up_args *a) {
    return a&&a->rows==2048u&&a->grouped_prefill==1u&&!a->grouped_decode&&
        a->output_rows==640u&&a->physical_k==2560u&&a->experts==512u&&
        a->top_k==11u&&a->shared_expert_id==512u&&
        a->input_stride>=2560u&&!(a->input_stride&7u)&&a->x.data&&
        !((uintptr_t)a->x.data&15u)&&a->packed_gate_up.data&&a->packed_gate_up.bytes&&
        !((uintptr_t)a->packed_gate_up.data&15u)&&
        (!a->packed_gate_up_kind||a->packed_gate_up_kind==LIE_EXPERT_PACK_IQ2_PAIR)&&
        !a->shared_gate_weights.data&&!a->shared_gate_weights.bytes&&
        !a->shared_up_weights.data&&!a->shared_up_weights.bytes&&
        a->route_plan.prefill==1u&&
        a->route_plan.route_tile==0u;
}
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_iq2_prefill_prepare(lie_error *);
lie_status lie_cuda_iq2_prefill_enqueue(const lie_cuda_qwen4exp_gate_up_args *,
    lie_error *);
#ifdef __cplusplus
}
#endif
#endif
