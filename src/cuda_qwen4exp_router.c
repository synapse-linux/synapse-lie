/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_router.h"
#include "cuda_moe_internal.h"
#include "cuda_qwen4exp_moe_internal.h"
#include "lie/cuda_qwen4exp_scalar_mm.h"

static lie_status shared_gate_decode(const lie_cuda_qwen4exp_router_args *a, lie_error *e) {
    const lie_cuda_qwen4exp_scalar_mm_args mm = {
        .abi_version = LIE_CUDA_QWEN4EXP_SCALAR_MM_ABI, .struct_bytes = sizeof(mm),
        .m = a->rows, .n = 1u, .k = a->hidden, .input_stride = a->hidden,
        .weight_type = a->shared_router.type, .output_f32 = 1u, .stream = a->stream,
        .x = a->x, .weights = a->shared_router.encoded, .output = a->shared_logit,
        .partials = a->q8_partials
    };
    lie_status st = lie_cuda_qwen4exp_scalar_mm_shared_gate_decode_enqueue(&mm, e);
    if (st == LIE_OK) {
        const uint32_t key[] = {a->mode, mm.weight_type, mm.m, mm.n, mm.k,
            LIE_Q4_PATH_F32_SHARED_GATE_COHORT_DECODE, LIE_Q4_FP8_NON_Q8, 1u, 1u, 1u};
        lie_qwen4exp_profile_record(a->shared_router.profile, key);
    }
    return st;
}

static lie_status enqueue(const lie_cuda_qwen4exp_router_args *a, int cohort, lie_error *e) {
    lie_cuda_qwen4exp_router_sizes s;
    lie_status st = lie_cuda_qwen4exp_router_validate(a, &s, e);
    if (st != LIE_OK) return st;
    st = lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&a->router,
        a->rows,a->hidden,a->x,a->router_logits,1,a->stream,a->q8_partials,a->mode,e);
    if (st != LIE_OK) return st;
    st = cohort ? shared_gate_decode(a, e)
        : lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(&a->shared_router,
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

lie_status lie_cuda_qwen4exp_router_enqueue(
    const lie_cuda_qwen4exp_router_args *a, lie_error *e) {
    return enqueue(a, 0, e);
}

lie_status lie_cuda_qwen4exp_router_shared_gate_enqueue(
    const lie_cuda_qwen4exp_router_args *a, lie_error *e) {
    if (!a || a->mode != LIE_CUDA_QMM_DECODE) return LIE_INVALID;
    return enqueue(a, 1, e);
}
