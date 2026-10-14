/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_q2_experts.h"
#include "cuda_spark_prefill_policy.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>

static lie_status invalid(lie_error *e, const char *message) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", message);
    return LIE_INVALID;
}

static int span_valid(lie_cuda_span s, uint64_t bytes, unsigned alignment) {
    uintptr_t p = (uintptr_t)s.data;
    return p && p % alignment == 0 && bytes <= s.bytes && bytes <= SIZE_MAX &&
           bytes <= UINTPTR_MAX - p;
}

static int overlaps(lie_cuda_span a, uint64_t an, lie_cuda_span b, uint64_t bn) {
    uintptr_t x = (uintptr_t)a.data, y = (uintptr_t)b.data;
    return an && bn && (x < y ? y - x < an : x - y < bn);
}

lie_status lie_cuda_qwen4exp_expert_launch_validate(
    const lie_cuda_qwen4exp_expert_launch *p,lie_error *e) {
    if(!p||p->abi_version!=LIE_CUDA_QWEN4EXP_EXPERT_LAUNCH_ABI||
       p->struct_bytes!=sizeof(*p)||!p->iq2_blocks||!p->q2_blocks||
       !p->gate_up_blocks||!p->shared_q2_blocks||!p->shared_gate_up_blocks||
       !p->packed_q2_blocks||!p->packed_gate_up_blocks||
       !p->packed_shared_q2_blocks||!p->packed_shared_gate_up_blocks||p->device<0)
        return invalid(e,"Invalid Qwen4Exp grouped-decode launch descriptor");
    return LIE_OK;
}

static lie_status route_plan_layout(uint32_t prefill,uint32_t decode, uint32_t rows, uint32_t slots,
                                    uint32_t experts, uint32_t shared_expert_id,
                                    void *stream, lie_cuda_span picks,
                                    const lie_cuda_expert_plan *plan,
                                    lie_cuda_expert_plan_sizes *sizes, lie_error *e) {
    if (!prefill&&!decode) {
        *sizes = (lie_cuda_expert_plan_sizes){0};
        return LIE_OK;
    }
    if (!rows || !plan || plan->abi_version != LIE_CUDA_EXPERT_ABI ||
        plan->struct_bytes != sizeof(*plan) || plan->rows != rows ||
        plan->slots != slots ||
        plan->experts != experts + (shared_expert_id == experts ? 1u : 0u) ||
        plan->prefill != prefill || (plan->route_tile != 0u && (!prefill || plan->route_tile != 16u)) ||
        plan->stream != stream ||
        plan->picks.data != picks.data || plan->picks.bytes < picks.bytes)
        return invalid(e, "Invalid Qwen4Exp grouped expert route plan");
    return lie_cuda_expert_plan_layout(plan, sizes, e);
}

static uint32_t route_rows_per_cta(uint32_t tile) {
    return tile == LIE_CUDA_QWEN4EXP_PREFILL_WIDE_ROUTE_ROWS_PER_CTA
        ? LIE_CUDA_QWEN4EXP_PREFILL_WIDE_ROUTE_ROWS_PER_CTA
        : LIE_CUDA_QWEN4EXP_PREFILL_ROUTE_ROWS_PER_CTA;
}

static int route_scratch_disjoint(const lie_cuda_expert_plan *p,
                                  const lie_cuda_expert_plan_sizes *s,
                                  const lie_cuda_span *spans, const uint64_t *bytes,
                                  size_t count) {
    const lie_cuda_span scratch[] = {p->members, p->items, p->counts, p->rank, p->hist};
    const uint64_t lengths[] = {s->members_bytes, s->items_bytes, s->counts_bytes,
                                s->rank_bytes, s->hist_bytes};
    for (size_t i = 0; i < sizeof(scratch) / sizeof(scratch[0]); ++i)
        for (size_t j = 0; j < count; ++j)
            if (overlaps(scratch[i], lengths[i], spans[j], bytes[j])) return 0;
    return 1;
}

lie_status lie_cuda_qwen4exp_expert_plan(
    const lie_cuda_qwen4exp_expert_args *a,
    lie_cuda_qwen4exp_expert_sizes *out, lie_error *e) {
    if (!a || !out || a->abi_version != LIE_CUDA_QWEN4EXP_Q2_EXPERTS_ABI ||
        a->struct_bytes != sizeof(*a) || !a->rows || !a->output_rows ||
        !a->physical_k || !a->logical_k || a->logical_k > a->physical_k ||
        a->input_stride < a->logical_k || !a->experts || a->experts > 512 ||
        !a->top_k || a->top_k > 32 || a->top_k > a->experts ||
        (a->shared_expert_id && a->shared_expert_id != a->experts) ||
        a->input_per_route > 1 || a->output_bf16 > 1 ||
        a->physical_k % 256 || a->input_stride > INT_MAX ||
        a->output_rows > INT_MAX || a->physical_k > INT_MAX ||
        a->rows > 65535u / a->top_k ||
        (a->weight_type != LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS &&
         a->weight_type != LIE_CUDA_QWEN4EXP_EXPERT_Q2_K) ||
        (a->weight_type == LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS &&
         a->logical_k != a->physical_k) || a->grouped_prefill > 1u || a->grouped_decode > 1u ||
        (a->grouped_prefill && a->grouped_decode) ||
        ((!a->packed_weights.data) != (!a->packed_weights.bytes)) ||
        (a->packed_weights.data &&
         (a->weight_type!=LIE_CUDA_QWEN4EXP_EXPERT_Q2_K ||
          a->output_rows%32u || a->logical_k%64u ||
          ((uintptr_t)a->packed_weights.data%16u))) ||
        ((!a->shared_weights.data) != (!a->shared_weights.bytes)) ||
        (a->shared_weights.data &&
         (a->weight_type != LIE_CUDA_QWEN4EXP_EXPERT_Q2_K ||
          a->shared_expert_id != a->experts || !a->input_per_route || a->logical_k%32u)))
        return invalid(e, "Invalid Qwen4Exp Q2 expert ABI, dimensions or source format");

    const uint64_t block_bytes =
        a->weight_type == LIE_CUDA_QWEN4EXP_EXPERT_IQ2_XXS ? 66u : 84u;
    const uint64_t blocks = a->physical_k / 256u;
    if ((uint64_t)a->output_rows > UINT64_MAX / a->experts ||
        (uint64_t)a->output_rows * a->experts > UINT64_MAX / blocks ||
        (uint64_t)a->output_rows * a->experts * blocks > UINT64_MAX / block_bytes)
        return invalid(e, "Qwen4Exp Q2 expert weight extent overflows");
    const uint64_t weights = (uint64_t)a->output_rows * a->experts * blocks * block_bytes;
    const uint64_t id_count = (uint64_t)a->rows * a->top_k;
    const uint64_t input_rows = a->input_per_route ? id_count : a->rows;
    const uint64_t input_elements = (input_rows - 1u) * a->input_stride + a->logical_k;
    const uint64_t output_count = id_count * a->output_rows;
    const uint64_t output_element_bytes = a->output_bf16 ? 2u : 4u;
    if (input_elements > UINT64_MAX / 2u || id_count > UINT64_MAX / 4u ||
        output_count > UINT64_MAX / output_element_bytes || input_elements * 2u > SIZE_MAX ||
        id_count * 4u > SIZE_MAX || output_count * output_element_bytes > SIZE_MAX || weights > SIZE_MAX)
        return invalid(e, "Qwen4Exp Q2 expert operand extent exceeds address space");
    if(a->grouped_decode) {
        lie_status launch_st=lie_cuda_qwen4exp_expert_launch_validate(&a->decode_launch,e);
        if(launch_st!=LIE_OK)return launch_st;
    }
    lie_cuda_expert_plan_sizes route_sizes;
    lie_status route_st = route_plan_layout(a->grouped_prefill, a->grouped_decode, a->rows, a->top_k,
        a->experts, a->shared_expert_id, a->stream, a->expert_ids,
        &a->route_plan, &route_sizes, e);
    if (route_st != LIE_OK) return route_st;
    const uint32_t route_rows = route_rows_per_cta(route_sizes.tile);
    const uint32_t groups_per_item = route_sizes.tile
        ? (route_sizes.tile + route_rows - 1u) / route_rows : 1u;
    const uint64_t grid_groups = route_sizes.max_items
        ? (uint64_t)route_sizes.max_items * groups_per_item : id_count;
    if (grid_groups > UINT32_MAX)
        return invalid(e, "Qwen4Exp Q2 expert route grid overflows");
    const uint32_t column_tile=a->grouped_prefill?
        lie_spark_grouped_prefill_width(route_sizes.tile,a->output_rows):
            LIE_CUDA_QWEN4EXP_DECODE_OUTPUT_ROWS_PER_WARP;
    *out = (lie_cuda_qwen4exp_expert_sizes){
        .input_bytes = input_elements * 2u,
        .weight_bytes = weights,
        .expert_id_bytes = id_count * 4u,
        .output_bytes = output_count * output_element_bytes,
        .shared_weight_bytes = a->shared_weights.data ?
            (uint64_t)a->output_rows*(a->logical_k/32u)*34u : 0u,
        .packed_weight_bytes = a->packed_weights.data ? weights : 0u,
        .grid_rows = (uint32_t)id_count,
        .grid_output = (a->output_rows + column_tile - 1u) / column_tile,
        .grid_groups = (uint32_t)grid_groups,
        .route_plan = route_sizes
    };
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_expert_validate(
    const lie_cuda_qwen4exp_expert_args *a,
    lie_cuda_qwen4exp_expert_sizes *out, lie_error *e) {
    lie_cuda_qwen4exp_expert_sizes s;
    lie_status st = lie_cuda_qwen4exp_expert_plan(a, &s, e);
    if (st != LIE_OK) return st;
    if (a->grouped_prefill || a->grouped_decode) {
        lie_cuda_expert_plan_sizes route_sizes;
        st = lie_cuda_expert_plan_validate(&a->route_plan, &route_sizes, e);
        if (st != LIE_OK) return st;
    }
    if (!a->stream || !span_valid(a->x, s.input_bytes, 2) ||
        ((a->weights.data||!a->packed_weights.data)?
         !span_valid(a->weights, s.weight_bytes, 2):a->weights.bytes!=0u) ||
        !span_valid(a->expert_ids, s.expert_id_bytes, 4) ||
        !span_valid(a->output, s.output_bytes, a->output_bf16 ? 2u : 4u) ||
        !span_valid(a->status, 4, 4) ||
        (s.shared_weight_bytes && !span_valid(a->shared_weights,s.shared_weight_bytes,2u)) ||
        (s.packed_weight_bytes && !span_valid(a->packed_weights,s.packed_weight_bytes,16u)))
        return invalid(e, "Invalid Qwen4Exp Q2 expert stream or buffer span");
    const lie_cuda_span spans[] = {a->x, a->weights, a->expert_ids, a->output, a->status,
        a->shared_weights,a->packed_weights};
    const uint64_t sizes[] = {s.input_bytes, a->weights.data?s.weight_bytes:0u, s.expert_id_bytes,
                              s.output_bytes, 4u, s.shared_weight_bytes,
                              s.packed_weight_bytes};
    for (size_t i = 0; i < sizeof(spans) / sizeof(spans[0]); ++i)
        for (size_t j = i + 1; j < sizeof(spans) / sizeof(spans[0]); ++j)
            if (overlaps(spans[i], sizes[i], spans[j], sizes[j]))
                return invalid(e, "Qwen4Exp Q2 expert buffers overlap");
    if ((a->grouped_prefill || a->grouped_decode) &&
        !route_scratch_disjoint(&a->route_plan, &s.route_plan, spans, sizes,
                                sizeof(spans) / sizeof(spans[0])))
        return invalid(e, "Qwen4Exp grouped-prefill scratch overlaps model buffers");
    *out = s;
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_gate_up_plan(
    const lie_cuda_qwen4exp_gate_up_args *a,
    lie_cuda_qwen4exp_gate_up_sizes *out, lie_error *e) {
    if (!a || !out || a->abi_version != LIE_CUDA_QWEN4EXP_GATE_UP_ABI ||
        a->struct_bytes != sizeof(*a) || !a->rows || !a->stream ||
        a->rows > 65535u / 11u || a->output_rows != 640u ||
        a->physical_k != 2560u || a->input_stride < a->physical_k ||
        a->input_stride > INT_MAX || a->experts != 512u || a->top_k != 11u ||
        a->shared_expert_id != a->experts || a->grouped_prefill > 1u ||
        a->grouped_decode > 1u || (a->grouped_prefill && a->grouped_decode) ||
        !isfinite(a->swiglu_limit) ||
        a->swiglu_limit < 0.f ||
        !lie_expert_iq2_pair_tile_bytes(a->packed_gate_up_kind) ||
        (a->packed_gate_up_kind && !a->packed_gate_up.data) ||
        ((!a->packed_gate_up.data) != (!a->packed_gate_up.bytes)) ||
        (a->packed_gate_up.data && ((uintptr_t)a->packed_gate_up.data%16u)) ||
        ((!a->shared_gate_weights.data) != (!a->shared_gate_weights.bytes)) ||
        ((!a->shared_up_weights.data) != (!a->shared_up_weights.bytes)) ||
        ((!a->shared_gate_weights.data) != (!a->shared_up_weights.data)))
        return invalid(e, "Invalid Qwen4Exp IQ2_XXS gate/up geometry or epilogue");

    const uint64_t routed_rows = (uint64_t)a->rows * a->top_k;
    const uint64_t weight_blocks = a->physical_k / 256u;
    const uint64_t weight_rows = (uint64_t)a->output_rows * a->experts;
    if (weight_rows > UINT64_MAX / weight_blocks ||
        weight_rows * weight_blocks > UINT64_MAX / 66u ||
        routed_rows > UINT64_MAX / a->output_rows)
        return invalid(e, "Qwen4Exp IQ2_XXS gate/up extent overflows");

    const uint64_t input_elements =
        (uint64_t)(a->rows - 1u) * a->input_stride + a->physical_k;
    const uint64_t output_elements = routed_rows * a->output_rows;
    if (input_elements > UINT64_MAX / 2u ||
        output_elements > UINT64_MAX / 2u ||
        input_elements * 2u > SIZE_MAX || output_elements * 2u > SIZE_MAX ||
        routed_rows > UINT64_MAX / 4u || weight_rows * weight_blocks * 66u > SIZE_MAX)
        return invalid(e, "Qwen4Exp IQ2_XXS gate/up exceeds addressable memory");

    if(a->grouped_decode) {
        lie_status launch_st=lie_cuda_qwen4exp_expert_launch_validate(&a->decode_launch,e);
        if(launch_st!=LIE_OK)return launch_st;
    }
    lie_cuda_expert_plan_sizes route_sizes;
    lie_status route_st = route_plan_layout(a->grouped_prefill, a->grouped_decode, a->rows, a->top_k,
        a->experts, a->shared_expert_id, a->stream, a->expert_ids,
        &a->route_plan, &route_sizes, e);
    if (route_st != LIE_OK) return route_st;
    const uint32_t route_rows = route_rows_per_cta(route_sizes.tile);
    const uint32_t groups_per_item = route_sizes.tile
        ? (route_sizes.tile + route_rows - 1u) / route_rows : 1u;
    const uint64_t grid_groups = route_sizes.max_items
        ? (uint64_t)route_sizes.max_items * groups_per_item : routed_rows;
    if (grid_groups > UINT32_MAX)
        return invalid(e, "Qwen4Exp gate/up route grid overflows");

    const uint64_t packed_tiles=(weight_rows/32u)*weight_blocks;
    const uint32_t packed_tile_bytes=lie_expert_iq2_pair_tile_bytes(a->packed_gate_up_kind);
    if(a->packed_gate_up.data && packed_tiles>SIZE_MAX/packed_tile_bytes)
        return invalid(e,"Qwen4Exp packed IQ2 gate/up exceeds addressable memory");
    const uint32_t column_tile=a->grouped_prefill?
        lie_spark_grouped_prefill_width(route_sizes.tile,a->output_rows):
            LIE_CUDA_QWEN4EXP_DECODE_OUTPUT_ROWS_PER_WARP;
    *out = (lie_cuda_qwen4exp_gate_up_sizes){
        .input_bytes = input_elements * 2u,
        .gate_weight_bytes = weight_rows * weight_blocks * 66u,
        .up_weight_bytes = weight_rows * weight_blocks * 66u,
        .expert_id_bytes = routed_rows * 4u,
        .output_bytes = output_elements * 2u,
        .shared_gate_weight_bytes = a->shared_gate_weights.data ?
            (uint64_t)a->output_rows*(a->physical_k/32u)*34u : 0u,
        .shared_up_weight_bytes = a->shared_up_weights.data ?
            (uint64_t)a->output_rows*(a->physical_k/32u)*34u : 0u,
        .packed_gate_up_bytes = a->packed_gate_up.data ?
            packed_tiles*packed_tile_bytes : 0u,
        .grid_rows = (uint32_t)routed_rows,
        .grid_output = (a->output_rows + column_tile - 1u) / column_tile,
        .grid_groups = (uint32_t)grid_groups,
        .route_plan = route_sizes
    };
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_gate_up_validate(
    const lie_cuda_qwen4exp_gate_up_args *a,
    lie_cuda_qwen4exp_gate_up_sizes *out, lie_error *e) {
    lie_cuda_qwen4exp_gate_up_sizes s;
    lie_status st = lie_cuda_qwen4exp_gate_up_plan(a, &s, e);
    if (st != LIE_OK) return st;
    if (a->grouped_prefill || a->grouped_decode) {
        lie_cuda_expert_plan_sizes route_sizes;
        st = lie_cuda_expert_plan_validate(&a->route_plan, &route_sizes, e);
        if (st != LIE_OK) return st;
    }
    if (!span_valid(a->x, s.input_bytes, 2u) ||
        ((a->gate_weights.data||!a->packed_gate_up.data)?
         !span_valid(a->gate_weights, s.gate_weight_bytes, 2u):a->gate_weights.bytes!=0u) ||
        ((a->up_weights.data||!a->packed_gate_up.data)?
         !span_valid(a->up_weights, s.up_weight_bytes, 2u):a->up_weights.bytes!=0u) ||
        !span_valid(a->expert_ids, s.expert_id_bytes, 4u) ||
        !span_valid(a->output, s.output_bytes, 2u) ||
        !span_valid(a->status, 4u, 4u) ||
        (s.shared_gate_weight_bytes &&
         (!span_valid(a->shared_gate_weights,s.shared_gate_weight_bytes,2u) ||
          !span_valid(a->shared_up_weights,s.shared_up_weight_bytes,2u))) ||
        (s.packed_gate_up_bytes &&
         !span_valid(a->packed_gate_up,s.packed_gate_up_bytes,16u)))
        return invalid(e, "Invalid Qwen4Exp IQ2_XXS gate/up loan span");
    const lie_cuda_span spans[] = {a->x, a->gate_weights, a->up_weights,
        a->expert_ids, a->output, a->status,a->shared_gate_weights,a->shared_up_weights,
        a->packed_gate_up};
    const uint64_t sizes[] = {s.input_bytes,a->gate_weights.data?s.gate_weight_bytes:0u,
        a->up_weights.data?s.up_weight_bytes:0u,
        s.expert_id_bytes, s.output_bytes, 4u,s.shared_gate_weight_bytes,s.shared_up_weight_bytes,
        s.packed_gate_up_bytes};
    for (size_t i = 0; i < sizeof(spans) / sizeof(spans[0]); ++i)
        for (size_t j = i + 1u; j < sizeof(spans) / sizeof(spans[0]); ++j)
            if (overlaps(spans[i], sizes[i], spans[j], sizes[j]))
                return invalid(e, "Qwen4Exp IQ2_XXS gate/up loans overlap");
    if ((a->grouped_prefill || a->grouped_decode) &&
        !route_scratch_disjoint(&a->route_plan, &s.route_plan, spans, sizes,
                                sizeof(spans) / sizeof(spans[0])))
        return invalid(e, "Qwen4Exp grouped-prefill scratch overlaps gate/up buffers");
    *out = s;
    return LIE_OK;
}
