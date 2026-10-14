/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_router.h"
#include "cuda_moe_internal.h"
#include <stdio.h>

lie_status lie_cuda_qwen4exp_router_enqueue(
    const lie_cuda_qwen4exp_router_args *a, lie_error *e) {
    lie_cuda_qwen4exp_router_sizes s;
    lie_status st = lie_cuda_qwen4exp_router_validate(a, &s, e);
    if (st != LIE_OK) return st;
    st = lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&a->router,
        a->rows,a->hidden,a->x,a->router_logits,1,a->stream,a->q8_partials,a->mode,e);
    if (st != LIE_OK) return st;
    st = lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&a->shared_router,
        a->rows,a->hidden,a->x,a->shared_logit,1,a->stream,a->q8_partials,a->mode,e);
    if (st != LIE_OK) return st;
    st = lie_cuda_qwen4exp_router_pack_enqueue(a->router_logits, a->shared_logit,
        a->logits, a->rows, a->stream, e);
    if (st != LIE_OK) return st;
    lie_cuda_moe_args selection = {0};
    selection.plan = (lie_cuda_expert_plan){
        .abi_version = LIE_CUDA_EXPERT_ABI,
        .struct_bytes = sizeof(lie_cuda_expert_plan),
        .rows = a->rows,
        .slots = LIE_CUDA_QWEN4EXP_ROUTER_SLOTS,
        .experts = LIE_CUDA_QWEN4EXP_ROUTER_EXPERTS + 1u,
        .prefill = 1,
        .stream = a->stream,
        .picks = a->expert_ids
    };
    selection.logits = a->logits;
    selection.weights = a->weights;
    return lie_cuda_moe_select(&selection, e);
}
