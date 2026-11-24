/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_ffn.h"
#include "deepseek41_device_internal.h"

static lie_deepseek41_dense_request shared_projection(uint32_t rows, bool down) {
    return (lie_deepseek41_dense_request){
        .inputs = down ? LIE_DEEPSEEK41_EXPERT_WIDTH : LIE_DEEPSEEK41_HIDDEN,
        .outputs = down ? LIE_DEEPSEEK41_HIDDEN : LIE_DEEPSEEK41_EXPERT_WIDTH,
        .rows = rows, .groups = 1u, .type = LIE_GGUF_Q8_0, .round_bf16 = true
    };
}

static bool shared_matches(const lie_gguf_tensor_info *t, const lie_deepseek41_dense_request *r,
    const lie_deepseek41_dense_plan *p) {
    return t && t->type == r->type && t->rank == 2u && t->dimensions[0] == r->inputs &&
           t->dimensions[1] == r->outputs && t->data_bytes == p->weight_bytes;
}

bool lie_deepseek41_ffn_weights_view(const lie_deepseek41_gguf_catalog *catalog,
    const lie_deepseek41_router_request *r, lie_deepseek41_ffn_weight_view *out) {
    lie_deepseek41_ffn_weight_view v;
    if (!r || !out ||
        !lie_deepseek41_hc_weights_view(catalog, r->layer, true, &v.hc) ||
        !lie_deepseek41_router_weights_view(catalog, r, &v.router) ||
        catalog->config.expert_width != LIE_DEEPSEEK41_EXPERT_WIDTH ||
        catalog->config.shared_experts != 1u || catalog->config.swiglu_limit != LIE_DEEPSEEK41_SWIGLU_LIMIT)
        return false;
    const lie_deepseek41_layer_tensors *layer = &catalog->layers[r->layer];
    v.shared_gate = layer->ffn_gate_shexp.info;
    v.shared_up = layer->ffn_up_shexp.info;
    v.shared_down = layer->ffn_down_shexp.info;
    const lie_deepseek41_dense_request pair = shared_projection(1u, false), down = shared_projection(1u, true);
    lie_deepseek41_dense_plan pair_plan, down_plan;
    if (!lie_deepseek41_dense_plan_make(&pair, &pair_plan) ||
        !lie_deepseek41_dense_plan_make(&down, &down_plan) ||
        !shared_matches(v.shared_gate, &pair, &pair_plan) || !shared_matches(v.shared_up, &pair, &pair_plan) ||
        !shared_matches(v.shared_down, &down, &down_plan))
        return false;
    *out = v;
    return true;
}

bool lie_deepseek41_ffn_bind(const lie_deepseek41_gguf_catalog *catalog,
    const lie_deepseek41_router_request *r, const lie_deepseek41_ffn_buffers *b, lie_deepseek41_ffn_binding *out) {
    lie_deepseek41_ffn_weight_view v;
    if (!b || !out || !lie_deepseek41_ffn_weights_view(catalog, r, &v))
        return false;
    lie_deepseek41_ffn_binding p = {
        .prepare = {.rows = r->rows, .previous = LIE_DEEPSEEK41_HC_SPLIT},
        .router = b->router, .routed = b->routed,
        .shared_pair = shared_projection(r->rows, false), .shared_down = shared_projection(r->rows, true),
        .expand = {.rows = r->rows, .add = true, .round_sum = true},
        .expansion = {
            .residual = b->hc.residual, .split = b->hc.split, .block = b->routed.output,
            .add = b->shared_output, .output = b->output_residual
        }
    };
    p.router.collapsed = b->hc.collapsed;
    p.routed.normalized = b->router.normalized;
    p.routed.weights = b->router.weights;
    lie_deepseek41_hc_prepare_plan prepare;
    lie_deepseek41_router_plan router;
    lie_deepseek41_routed_plan routed;
    lie_deepseek41_dense_plan pair;
    if (!lie_deepseek41_hc_prepare_bind(&p.prepare, &b->hc, &prepare) ||
        !lie_deepseek41_router_bind(catalog, r, &p.router, &router) ||
        !(b->routed_capacity ? lie_deepseek41_routed_window_storage(r->rows, b->routed_capacity, &routed)
                             : lie_deepseek41_routed_plan_make(r->rows, &routed)) ||
        !lie_deepseek41_dense_plan_make(&p.shared_pair, &pair))
        return false;

    /* Each logical buffer occurs exactly once, including values shared
     * across multiple operators. Cross-stage aliases are refused here. */
    const lie_deepseek41_device_span spans[] = {
        b->hc.residual, b->hc.prior, b->hc.flat_norm, b->hc.mix, b->hc.split, b->hc.collapsed,
        b->hc.weights.projection, b->hc.weights.scales, b->hc.weights.bias,
        b->router.norm_weight, b->router.gate, b->router.bias, b->router.normalized,
        b->router.logits, b->router.selected, b->router.weights,
        b->shared_gate, b->shared_up, b->shared_down,
        b->shared_gate_result, b->shared_up_result, b->shared_middle, b->shared_output,
        b->routed.slots, b->routed.input_q8, b->routed.middle, b->routed.output,
        b->routed.lane_carry, b->output_residual
    };
    const size_t need[] = {
        prepare.residual_bytes, prepare.previous_bytes, prepare.residual_bytes,
        prepare.split_bytes, prepare.split_bytes, prepare.flat_bytes,
        (size_t)v.hc.projection->data_bytes, (size_t)v.hc.scales->data_bytes, (size_t)v.hc.bias->data_bytes,
        (size_t)v.router.norm->data_bytes, (size_t)v.router.gate->data_bytes, (size_t)v.router.bias->data_bytes,
        routed.normalized_bytes, r->rows * (size_t)v.router.bias->data_bytes,
        (size_t)r->rows * LIE_DEEPSEEK41_EXPERTS_PER_TOKEN * sizeof(int32_t), routed.weight_bytes,
        (size_t)v.shared_gate->data_bytes, (size_t)v.shared_up->data_bytes, (size_t)v.shared_down->data_bytes,
        pair.output_bytes, pair.output_bytes, pair.output_bytes, routed.output_bytes,
        routed.slot_bytes, routed.input_q8_bytes, routed.middle_bytes, routed.output_bytes,
        routed.carry_bytes, prepare.residual_bytes
    };
    const size_t f32 = _Alignof(float), q8 = _Alignof(uint16_t);
    const size_t align[] = {
        f32, f32, f32, f32, f32, f32, q8, f32, f32,
        f32, f32, f32, f32, f32, _Alignof(int32_t), f32,
        q8, q8, q8, f32, f32, f32, f32,
        _Alignof(lie_deepseek41_routed_slot), f32, f32, f32, f32, f32
    };
    _Static_assert(sizeof(spans) / sizeof(*spans) == sizeof(need) / sizeof(*need), "FFN span sizes");
    _Static_assert(sizeof(spans) / sizeof(*spans) == sizeof(align) / sizeof(*align), "FFN span alignment");
    if (!lie_deepseek41_spans_valid(spans, need, align, sizeof(spans) / sizeof(*spans)))
        return false;
    p.shared_activation = (lie_gpu_launch_grid){(r->rows * LIE_DEEPSEEK41_EXPERT_WIDTH + 255u) / 256u, 1u, 1u, 256u};
    *out = p;
    return true;
}
