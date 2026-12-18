/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_MOE_PROFILE_INTERNAL_H
#define LIE_CUDA_QWEN4EXP_MOE_PROFILE_INTERNAL_H
#include "lie/cuda_qwen4exp_moe.h"
#include "lie/cuda_qwen4exp_q4_experts.h"
#include "lie/kernel_plan.h"
#include <stdlib.h>

#ifndef LIE_SPARK_Q4_GROUPED_PREFILL
#define LIE_SPARK_Q4_GROUPED_PREFILL 0
#endif

enum { LIE_QWEN4EXP_MOE_ROUTES = 11u, LIE_QWEN4EXP_MOE_EXPERTS = 513u };

/* Check the actual phase here. Q4 prefill also uses DECODE router math. */
static inline bool lie_qwen4exp_moe_shared_gate_decode(const lie_cuda_qwen4exp_moe_args *a) {
    return a && a->mode == LIE_CUDA_QMM_DECODE && a->rows >= 2u && a->rows <= 8u &&
        a->input_stride == 2560u && a->shared_router.type == LIE_GGUF_F32 &&
        a->gate_experts.type == LIE_GGUF_IQ2_XXS && a->up_experts.type == LIE_GGUF_IQ2_XXS &&
        a->down_experts.type == LIE_GGUF_Q2_K;
}

static inline int lie_qwen4exp_moe_q4_profile(const lie_cuda_qwen4exp_moe_args *a) {
    return a && a->gate_experts.type == LIE_GGUF_Q4_K && a->up_experts.type == LIE_GGUF_Q4_K &&
        a->down_experts.type == LIE_GGUF_MXFP4;
}
static inline bool lie_qwen4exp_moe_q4_grouped_rows(uint32_t rows) {
    return rows == 2048u ||
        (rows >= 1024u && rows < 2048u && lie_kernel_variant_enabled(true,
            getenv("LIE_DIAG_SPARK_Q4_GROUPED_TAIL_PREFILL")));
}
static inline int lie_qwen4exp_moe_uses_route_plan(const lie_cuda_qwen4exp_moe_args *a, int q4) {
    const int prefill = a->mode == LIE_CUDA_QMM_PREFILL;
    if (!q4) return prefill || a->decode_launch.abi_version;
    if (!prefill || !lie_qwen4exp_moe_q4_grouped_rows(a->rows)) return 0;
    return lie_kernel_variant_enabled(LIE_SPARK_Q4_GROUPED_PREFILL,
        getenv("LIE_DIAG_SPARK_Q4_GROUPED_PREFILL"));
}
static inline int lie_qwen4exp_moe_q4_shared_prefill(
    const lie_cuda_qwen4exp_moe_args *a, int grouped) {
    const int original_precision = !a->shared_gate.fp8_prefill_budget_bytes &&
        !a->shared_up.fp8_prefill_budget_bytes && !a->shared_down.fp8_prefill_budget_bytes;
    return a->mode == LIE_CUDA_QMM_PREFILL && a->rows == 2048u &&
        a->shared_gate.type == LIE_GGUF_Q8_0 && a->shared_up.type == LIE_GGUF_Q8_0 &&
        a->shared_down.type == LIE_GGUF_Q8_0 && original_precision &&
        lie_kernel_variant_enabled(grouped, getenv("LIE_DIAG_SPARK_Q4_SHARED_Q8_PREFILL"));
}
static inline lie_cuda_expert_plan lie_qwen4exp_moe_route_plan(
    const lie_cuda_qwen4exp_moe_args *a, int q4) {
    uint32_t route_tile = 0u;
    if (q4) {
        const int compact = lie_kernel_variant_enabled(false, getenv("LIE_DIAG_SPARK_Q4_COMPACT_ROUTES"));
        route_tile = compact ? LIE_CUDA_EXPERT_Q4_COMPACT_ROUTE_TILE : LIE_CUDA_EXPERT_Q4_ROUTE_TILE;
    }
    return (lie_cuda_expert_plan){
        .abi_version = LIE_CUDA_EXPERT_ABI, .struct_bytes = sizeof(lie_cuda_expert_plan),
        .rows = a->rows, .slots = LIE_QWEN4EXP_MOE_ROUTES, .experts = LIE_QWEN4EXP_MOE_EXPERTS,
        .prefill = a->mode == LIE_CUDA_QMM_PREFILL, .stream = a->stream, .picks = a->expert_ids,
        .members = a->route_members, .items = a->route_items, .counts = a->route_counts,
        .rank = a->route_rank, .hist = a->route_hist,
        .route_tile = route_tile
    };
}
static inline lie_cuda_qwen4exp_q4_experts_args lie_qwen4exp_moe_q4_experts(const lie_cuda_qwen4exp_moe_args *a) {
    return (lie_cuda_qwen4exp_q4_experts_args){.abi_version = LIE_CUDA_QWEN4EXP_Q4_EXPERTS_ABI,
        .struct_bytes = sizeof(lie_cuda_qwen4exp_q4_experts_args), .rows = a->rows,
        .input_stride = a->input_stride, .output_f32 = a->mode == LIE_CUDA_QMM_DECODE,
        .swiglu_limit = a->swiglu_limit, .stream = a->stream, .gate = a->gate_experts,
        .up = a->up_experts, .down = a->down_experts, .x = a->x, .expert_ids = a->expert_ids,
        .activations = a->routed_activations, .output = a->expert_outputs, .status = a->status};
}
#endif
