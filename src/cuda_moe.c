/* SPDX-License-Identifier: MIT */
#include "cuda_moe_internal.h"
static lie_status enqueue(const lie_cuda_moe_args *a,int pairs,lie_cuda_span guard,lie_error *e) {
    lie_cuda_moe_sizes sizes;lie_status s=guard.data?lie_cuda_moe_pairs_guard_validate(a,guard,e):pairs?lie_cuda_moe_pairs_validate(a,&sizes,e):lie_cuda_moe_validate(a,&sizes,e);if (s!=LIE_OK) return s;
    s=guard.data?lie_cuda_moe_router_guard(a,guard,e):lie_cuda_moe_router(a,e);if (s!=LIE_OK) return s;
    s=guard.data?lie_cuda_moe_select_guard(a,guard,e):lie_cuda_moe_select(a,e);if (s!=LIE_OK) return s;
    s=lie_cuda_experts_route_enqueue(&a->plan,e);if (s!=LIE_OK) return s;
    lie_cuda_expert_args v={.plan=a->plan,.launch=a->launch,.k=a->dims,.n=a->width,
        .input_stride=a->input_stride,.epilogue=2,.limit=a->limit,.x=a->x,.weights=a->gate_up,.output=a->act};
    s=lie_cuda_experts_enqueue(&v,e);if (s!=LIE_OK) return s;
    v.k=a->width;v.n=a->dims;v.input_stride=a->width;v.epilogue=a->plan.prefill?3:0;v.limit=0;
    v.x=a->act;v.weights=a->down;v.output=a->pair_output;
    s=lie_cuda_experts_enqueue(&v,e);return s==LIE_OK && !pairs?lie_cuda_moe_combine(a,e):s;
}
lie_status lie_cuda_moe_enqueue(const lie_cuda_moe_args *a,lie_error *e) { return enqueue(a,0,(lie_cuda_span){0},e); }
lie_status lie_cuda_moe_pairs_enqueue(const lie_cuda_moe_args *a,lie_error *e) { return enqueue(a,1,(lie_cuda_span){0},e); }

lie_status lie_cuda_moe_pairs_guard_enqueue(const lie_cuda_moe_args *a,lie_cuda_span guard,lie_error *e) {
    lie_status s=lie_cuda_moe_pairs_guard_validate(a,guard,e);return s==LIE_OK?enqueue(a,1,guard,e):s;
}
