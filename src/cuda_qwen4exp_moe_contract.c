/* SPDX-License-Identifier: MIT */
#include "lie/cuda_qwen4exp_moe.h"
#include "lie/gguf.h"
#include "cuda_qwen4exp_moe_profile_internal.h"
#include "cuda_qwen4exp_moe_internal.h"
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdint.h>

enum { HIDDEN = 2560u, ROUTED = 512u, ROUTES = 11u, WIDTH = 640u, DOWN_K = 768u };

static lie_status invalid(lie_error *e, const char *message) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", message);
    return LIE_INVALID;
}
static int mul_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (a && b > UINT64_MAX / a) return 0;
    *out = a * b;
    return 1;
}
static int add_u64(uint64_t a, uint64_t b, uint64_t *out) {
    if (b > UINT64_MAX - a) return 0;
    *out = a + b;
    return 1;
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
static int view_shape(const lie_cuda_qwen4exp_tensor_view *v, uint32_t rank,
                      uint32_t type, const uint64_t *dims) {
    if (!v || v->rank != rank || v->type != type) return 0;
    if(v->packed_only) {
        if(v->encoded.data||v->encoded.bytes||
           (type==LIE_GGUF_IQ2_XXS?!lie_expert_iq2_pair_tile_bytes(v->packed_only):
            v->packed_only!=LIE_EXPERT_PACK_Q2_DOWN))return 0;
    } else if(!v->encoded.data)return 0;
    for (uint32_t i = 0; i < rank; ++i)
        if (v->dimensions[i] != dims[i]) return 0;
    return 1;
}
static int native_dense_type(uint32_t type) {
    return type==LIE_GGUF_Q8_0||type==LIE_GGUF_F32||
           type==LIE_GGUF_F16||type==LIE_GGUF_BF16;
}
static unsigned native_dense_alignment(uint32_t type) {
    return type==LIE_GGUF_F32?4u:2u;
}
static int native_dense_shape(const lie_cuda_qwen4exp_tensor_view *v,
    uint32_t rank,const uint64_t *dims) {
    if(!v||!v->encoded.data||v->rank!=rank||!native_dense_type(v->type))return 0;
    for(uint32_t i=0;i<rank;++i)if(v->dimensions[i]!=dims[i])return 0;
    return 1;
}
static int q8_bytes(uint32_t k, uint32_t n, uint64_t *bytes) {
    uint64_t row;
    return k && n && k % 32u == 0 && mul_u64(k / 32u, 34u, &row) &&
           mul_u64(row, n, bytes);
}
static int native_dense_bytes(const lie_cuda_qwen4exp_tensor_view *v,
    uint32_t k,uint32_t n,uint64_t *bytes) {
    uint64_t elements;
    if(!v||!bytes||!mul_u64(k,n,&elements))return 0;
    if(v->type==LIE_GGUF_Q8_0)return q8_bytes(k,n,bytes);
    if(v->type==LIE_GGUF_F32) {
        if(elements>UINT64_MAX/4u)return 0;
        *bytes=elements*4u;return 1;
    }
    if(v->type==LIE_GGUF_F16||v->type==LIE_GGUF_BF16) {
        if(elements>UINT64_MAX/2u)return 0;
        *bytes=elements*2u;return 1;
    }
    return 0;
}
static int iq2_bytes(uint32_t k, uint32_t n, uint32_t experts, uint64_t *bytes) {
    uint64_t blocks, rows;
    return k && n && experts && k % 256u == 0 &&
           mul_u64(k / 256u, 66u, &blocks) && mul_u64(n, experts, &rows) &&
           mul_u64(rows, blocks, bytes);
}
static int q2k_bytes(uint32_t k, uint32_t n, uint32_t experts, uint64_t *bytes) {
    uint64_t blocks, rows;
    return k && n && experts && k % 256u == 0 &&
           mul_u64(k / 256u, 84u, &blocks) && mul_u64(n, experts, &rows) &&
           mul_u64(rows, blocks, bytes);
}

lie_status lie_cuda_qwen4exp_moe_plan(
    const lie_cuda_qwen4exp_moe_args *a,
    lie_cuda_qwen4exp_moe_sizes *out, lie_error *e) {
    if (!a || !out || a->abi_version != LIE_CUDA_QWEN4EXP_MOE_ABI ||
        a->struct_bytes != sizeof(*a) || a->mode>LIE_CUDA_QMM_PREFILL || !a->rows || a->rows > 65535u / ROUTES ||
        a->input_stride < HIDDEN || a->input_stride > INT_MAX || !a->stream ||
        !isfinite(a->swiglu_limit) || a->swiglu_limit < 0.f || a->shared_expert_fused>1u ||
        !lie_expert_iq2_pair_tile_bytes(a->packed_gate_up_kind) ||
        (a->packed_gate_up_kind && !a->packed_gate_up.data) ||
        (a->gate_experts.packed_only && a->gate_experts.packed_only!=
            (a->packed_gate_up_kind?a->packed_gate_up_kind:LIE_EXPERT_PACK_IQ2_PAIR)) ||
        (a->up_experts.packed_only && a->up_experts.packed_only!=
            (a->packed_gate_up_kind?a->packed_gate_up_kind:LIE_EXPERT_PACK_IQ2_PAIR)) ||
        ((!a->packed_gate_up.data)!=(!a->packed_gate_up.bytes)) ||
        ((!a->packed_down.data)!=(!a->packed_down.bytes)) ||
        (a->packed_down.data && ((uintptr_t)a->packed_down.data%16u)))
        return invalid(e, "Invalid Qwen4Exp MoE ABI, dimensions, stream or activation limit");

    if(a->decode_launch.abi_version) {
        lie_status launch_st=lie_cuda_qwen4exp_expert_launch_validate(&a->decode_launch,e);
        if(launch_st!=LIE_OK)return launch_st;
    } else if(a->decode_launch.struct_bytes||a->decode_launch.iq2_blocks||
              a->decode_launch.q2_blocks||a->decode_launch.gate_up_blocks||
              a->decode_launch.shared_q2_blocks||a->decode_launch.shared_gate_up_blocks||
              a->decode_launch.packed_q2_blocks||a->decode_launch.packed_gate_up_blocks||
              a->decode_launch.packed_shared_q2_blocks||a->decode_launch.packed_shared_gate_up_blocks||
              a->decode_launch.device)
        return invalid(e,"Empty Qwen4Exp MoE decode launch must be all zero");
    const int q4 = lie_qwen4exp_moe_q4_profile(a);
    if (q4 && (a->shared_expert_fused || a->decode_launch.abi_version ||
        a->packed_gate_up.data || a->packed_down.data ||
        a->router.type != LIE_GGUF_F32 || a->shared_router.type != LIE_GGUF_F32 ||
        a->shared_gate.type != LIE_GGUF_Q8_0 || a->shared_up.type != LIE_GGUF_Q8_0 ||
        a->shared_down.type != LIE_GGUF_Q8_0 ||
        a->route_members.data || a->route_members.bytes || a->route_items.data || a->route_items.bytes ||
        a->route_counts.data || a->route_counts.bytes || a->route_rank.data || a->route_rank.bytes ||
        a->route_hist.data || a->route_hist.bytes))
        return invalid(e, "Q4 MoE requires direct routes, F32 routers and separate Q8_0 shared weights");
    const uint64_t router_dims[2] = {HIDDEN, ROUTED};
    const uint64_t shared_router_dims[1] = {HIDDEN};
    const uint64_t gate_dims[3] = {HIDDEN, WIDTH, ROUTED};
    const uint64_t down_dims[3] = {q4 ? WIDTH : DOWN_K, HIDDEN, ROUTED};
    const uint64_t shared_gate_dims[2] = {HIDDEN, WIDTH};
    const uint64_t shared_down_dims[2] = {WIDTH, HIDDEN};
    if (!native_dense_shape(&a->router, 2, router_dims) ||
        !native_dense_shape(&a->shared_router, 1, shared_router_dims) ||
        !view_shape(&a->gate_experts, 3, q4 ? LIE_GGUF_Q4_K : LIE_GGUF_IQ2_XXS, gate_dims) ||
        !view_shape(&a->up_experts, 3, q4 ? LIE_GGUF_Q4_K : LIE_GGUF_IQ2_XXS, gate_dims) ||
        !view_shape(&a->down_experts, 3, q4 ? LIE_GGUF_MXFP4 : LIE_GGUF_Q2_K, down_dims) ||
        !native_dense_shape(&a->shared_gate, 2, shared_gate_dims) ||
        !native_dense_shape(&a->shared_up, 2, shared_gate_dims) ||
        !native_dense_shape(&a->shared_down, 2, shared_down_dims))
        return invalid(e, "Qwen4Exp MoE dense or routed tensor views differ from the source profile");
    const int pair=lie_qwen4exp_moe_shared_pair(a);
    if(a->shared_pair_layer>LIE_QWEN4EXP_Q2_LAYERS ||
       (pair && (q4 || a->input_stride!=LIE_Q8_SHARED_PAIR_K ||
        a->shared_gate.type!=LIE_GGUF_Q8_0 || a->shared_up.type!=LIE_GGUF_Q8_0)))
        return invalid(e,"Joined shared Q8 gate/up requires an original Q2 layer");
    if(a->shared_expert_fused &&
       (a->shared_gate.type!=LIE_GGUF_Q8_0 || a->shared_up.type!=LIE_GGUF_Q8_0 ||
        a->shared_down.type!=LIE_GGUF_Q8_0))
        return invalid(e,"Fused Qwen4Exp shared expert requires original Q8_0 matrices");
    if(((a->gate_experts.packed_only||a->up_experts.packed_only)&&!a->packed_gate_up.data)||
       (a->down_experts.packed_only&&!a->packed_down.data))
        return invalid(e,"Packed-only experts require their selected phase's packed loans");

    uint64_t gate_weight_bytes, down_weight_bytes;
    if (q4) {
        const lie_cuda_qwen4exp_q4_experts_args routed = lie_qwen4exp_moe_q4_experts(a);
        lie_cuda_qwen4exp_q4_experts_sizes sizes;
        const lie_status st = lie_cuda_qwen4exp_q4_experts_plan(&routed, &sizes, e);
        if (st != LIE_OK) return st;
        gate_weight_bytes = sizes.gate_bytes;
        down_weight_bytes = sizes.down_bytes;
    } else if (!iq2_bytes(HIDDEN, WIDTH, ROUTED, &gate_weight_bytes) ||
               !q2k_bytes(DOWN_K, HIDDEN, ROUTED, &down_weight_bytes)) {
        return invalid(e, "Qwen4Exp MoE routed weight extent overflows");
    }

    uint64_t id_rows, input_elements, router_bytes, shared_router_bytes;
    uint64_t shared_gate_bytes, shared_up_bytes, shared_down_bytes;
    uint64_t input_bytes, routed_logits_bytes, packed_logits_bytes, route_bytes;
    uint64_t activation_elements, shared_elements, routed_down_elements;
    if (!mul_u64(a->rows, ROUTES, &id_rows) ||
        !mul_u64(a->rows - 1u, a->input_stride, &input_elements) ||
        !add_u64(input_elements, HIDDEN, &input_elements) ||
        input_elements > UINT64_MAX / 2u ||
        !native_dense_bytes(&a->router,HIDDEN,ROUTED,&router_bytes) ||
        !native_dense_bytes(&a->shared_router,HIDDEN,1u,&shared_router_bytes) ||
        !native_dense_bytes(&a->shared_gate,HIDDEN,WIDTH,&shared_gate_bytes) ||
        !native_dense_bytes(&a->shared_up,HIDDEN,WIDTH,&shared_up_bytes) ||
        !native_dense_bytes(&a->shared_down,WIDTH,HIDDEN,&shared_down_bytes) ||
        !mul_u64(a->rows, ROUTED, &routed_logits_bytes) ||
        !mul_u64(routed_logits_bytes, 4u, &routed_logits_bytes) ||
        !mul_u64(a->rows, ROUTES, &route_bytes) ||
        !mul_u64(route_bytes, 4u, &route_bytes) ||
        !mul_u64(id_rows, WIDTH, &activation_elements) ||
        activation_elements > UINT64_MAX / 2u ||
        !mul_u64(a->rows, WIDTH, &shared_elements) ||
        !mul_u64(id_rows, HIDDEN, &routed_down_elements) ||
        routed_down_elements > UINT64_MAX / 4u ||
        shared_elements > UINT64_MAX / 4u ||
        (uint64_t)a->rows * HIDDEN > UINT64_MAX / 2u)
        return invalid(e, "Qwen4Exp MoE extent overflows");
    input_bytes = input_elements * 2u;
    if (!mul_u64(a->rows, ROUTED + 1u, &packed_logits_bytes) ||
        !mul_u64(packed_logits_bytes, 4u, &packed_logits_bytes))
        return invalid(e, "Qwen4Exp MoE router extent overflows");
    lie_cuda_expert_plan_sizes route_plan_sizes = {0};
    if (!q4 && (a->mode==LIE_CUDA_QMM_PREFILL || a->decode_launch.abi_version)) {
        lie_cuda_expert_plan route_plan = {
            .abi_version = LIE_CUDA_EXPERT_ABI,
            .struct_bytes = sizeof(route_plan),
            .rows = a->rows,
            .slots = ROUTES,
            .experts = ROUTED + 1u,
            .prefill = a->mode==LIE_CUDA_QMM_PREFILL,
            .stream = a->stream,
            .picks = a->expert_ids,
            .members = a->route_members,
            .items = a->route_items,
            .counts = a->route_counts,
            .rank = a->route_rank,
            .hist = a->route_hist,
            .route_tile = 0u
        };
        lie_status route_status = lie_cuda_expert_plan_layout(
            &route_plan, &route_plan_sizes, e);
        if (route_status != LIE_OK) return route_status;
    }
    *out = (lie_cuda_qwen4exp_moe_sizes){
        .packed_gate_up_bytes=a->packed_gate_up.data?
            (UINT64_C(512)*640u/32u)*10u*lie_expert_iq2_pair_tile_bytes(a->packed_gate_up_kind):0u,
        .input_bytes = input_bytes,
        .router_weight_bytes = router_bytes,
        .shared_router_weight_bytes = shared_router_bytes,
        .gate_weight_bytes = gate_weight_bytes,
        .up_weight_bytes = gate_weight_bytes,
        .down_weight_bytes = down_weight_bytes,
        .shared_gate_weight_bytes = shared_gate_bytes,
        .shared_up_weight_bytes = shared_up_bytes,
        .shared_down_weight_bytes = shared_down_bytes,
        .router_logits_bytes = routed_logits_bytes,
        .shared_logit_bytes = (uint64_t)a->rows * 4u,
        .logits_bytes = packed_logits_bytes,
        .expert_id_bytes = route_bytes,
        .route_weight_bytes = route_bytes,
        .routed_activation_bytes = activation_elements * 2u,
        .shared_gate_logits_bytes = pair ? LIE_Q8_SHARED_PAIR_LOGIT_BYTES : shared_elements * 4u,
        .shared_up_logits_bytes = pair ? 0u : shared_elements * 4u,
        .shared_activation_bytes = shared_elements * 2u,
        .shared_down_bytes = shared_elements * (HIDDEN / WIDTH) *
            (a->mode==LIE_CUDA_QMM_DECODE?4u:2u),
        .expert_output_bytes = routed_down_elements *
            (a->mode==LIE_CUDA_QMM_DECODE?4u:2u),
        .status_bytes = 4u,
        .route_plan = route_plan_sizes
    };
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_moe_validate(
    const lie_cuda_qwen4exp_moe_args *a,
    lie_cuda_qwen4exp_moe_sizes *out, lie_error *e) {
    lie_cuda_qwen4exp_moe_sizes s;
    lie_status st = lie_cuda_qwen4exp_moe_plan(a, &s, e);
    if (st != LIE_OK) return st;
    const int q4 = lie_qwen4exp_moe_q4_profile(a);
    const lie_cuda_span spans[] = {
        a->x, a->router.encoded, a->shared_router.encoded,
        a->gate_experts.encoded, a->up_experts.encoded, a->down_experts.encoded,
        a->shared_gate.encoded, a->shared_up.encoded, a->shared_down.encoded,
        a->router_logits, a->shared_logit, a->logits, a->expert_ids, a->route_weights,
        a->routed_activations, a->shared_gate_logits, a->shared_up_logits,
        a->shared_activations, a->shared_down_output, a->expert_outputs, a->status,
        a->q8_partials,a->packed_gate_up,a->packed_down
    };
    const uint64_t bytes[] = {
        s.input_bytes, s.router_weight_bytes, s.shared_router_weight_bytes,
        a->gate_experts.packed_only?0u:s.gate_weight_bytes,
        a->up_experts.packed_only?0u:s.up_weight_bytes,
        a->down_experts.packed_only?0u:s.down_weight_bytes,
        s.shared_gate_weight_bytes, s.shared_up_weight_bytes, s.shared_down_weight_bytes,
        s.router_logits_bytes, s.shared_logit_bytes, s.logits_bytes,
        s.expert_id_bytes, s.route_weight_bytes, s.routed_activation_bytes,
        s.shared_gate_logits_bytes, s.shared_up_logits_bytes, s.shared_activation_bytes,
        s.shared_down_bytes, s.expert_output_bytes, s.status_bytes,
        a->q8_partials.bytes,s.packed_gate_up_bytes,
        a->packed_down.data?s.down_weight_bytes:0u
    };
    const unsigned alignment[] = {
        2u, native_dense_alignment(a->router.type),
        native_dense_alignment(a->shared_router.type),
        2u, 2u, q4 ? 1u : 2u, native_dense_alignment(a->shared_gate.type),
        native_dense_alignment(a->shared_up.type),
        native_dense_alignment(a->shared_down.type),
        4u, 4u, 4u, 4u, 4u, 2u, 4u, 4u, 2u,
        a->mode==LIE_CUDA_QMM_DECODE?4u:2u,
        a->mode==LIE_CUDA_QMM_DECODE?4u:2u, 4u,4u,16u,16u
    };
    for (size_t i = 0; i < sizeof(spans) / sizeof(spans[0]); ++i) {
        if(!bytes[i]) {
            if(spans[i].data||spans[i].bytes)
                return invalid(e,"Empty Qwen4Exp MoE optional buffer must have no loan");
            continue;
        }
        if (!span_valid(spans[i], bytes[i], alignment[i]))
            return invalid(e, "Invalid Qwen4Exp MoE buffer loan or alignment");
        for (size_t j = 0; j < i; ++j)
            if (overlaps(spans[i], bytes[i], spans[j], bytes[j]))
                return invalid(e, "Qwen4Exp MoE input, weights and workspaces overlap");
    }
    if (q4) {
        const lie_cuda_qwen4exp_q4_experts_args routed = lie_qwen4exp_moe_q4_experts(a);
        lie_cuda_qwen4exp_q4_experts_sizes sizes;
        st = lie_cuda_qwen4exp_q4_experts_validate(&routed, &sizes, e);
        if (st != LIE_OK) return st;
    } else if (s.route_plan.pairs) {
        lie_cuda_expert_plan route_plan = {
            .abi_version = LIE_CUDA_EXPERT_ABI,
            .struct_bytes = sizeof(route_plan),
            .rows = a->rows,
            .slots = ROUTES,
            .experts = ROUTED + 1u,
            .prefill = a->mode==LIE_CUDA_QMM_PREFILL,
            .stream = a->stream,
            .picks = a->expert_ids,
            .members = a->route_members,
            .items = a->route_items,
            .counts = a->route_counts,
            .rank = a->route_rank,
            .hist = a->route_hist,
            .route_tile = 0u
        };
        lie_cuda_expert_plan_sizes route_sizes;
        st = lie_cuda_expert_plan_validate(&route_plan, &route_sizes, e);
        if (st != LIE_OK) return st;
        const lie_cuda_span scratch[] = {a->route_members, a->route_items,
            a->route_counts, a->route_rank, a->route_hist};
        const uint64_t scratch_bytes[] = {route_sizes.members_bytes, route_sizes.items_bytes,
            route_sizes.counts_bytes, route_sizes.rank_bytes, route_sizes.hist_bytes};
        for (size_t i = 0; i < sizeof(scratch) / sizeof(scratch[0]); ++i)
            for (size_t j = 0; j < sizeof(spans) / sizeof(spans[0]); ++j)
                if (overlaps(scratch[i], scratch_bytes[i], spans[j], bytes[j]))
                    return invalid(e, "Qwen4Exp MoE grouped-route scratch overlaps model buffers");
        for (size_t i = 0; i < sizeof(scratch) / sizeof(scratch[0]); ++i)
            for (size_t j = 0; j < i; ++j)
                if (overlaps(scratch[i], scratch_bytes[i], scratch[j], scratch_bytes[j]))
                    return invalid(e, "Qwen4Exp MoE grouped-route scratch overlaps");
    }
    *out = s;
    return LIE_OK;
}
