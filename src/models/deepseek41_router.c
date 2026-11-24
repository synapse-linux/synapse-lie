/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_router.h"
#include "deepseek41_device_internal.h"

static bool f32_weight(const lie_gguf_tensor_info *t, uint32_t width, uint32_t rows) {
    return t && t->type == LIE_GGUF_F32 && t->rank == (rows ? 2u : 1u) &&
           t->dimensions[0] == width && (!rows || t->dimensions[1] == rows) &&
           t->data_bytes == (uint64_t)width * (rows ? rows : 1u) * sizeof(float);
}

bool lie_deepseek41_router_weights_view(const lie_deepseek41_gguf_catalog *catalog,
    const lie_deepseek41_router_request *r, lie_deepseek41_router_weight_view *out) {
    if (!catalog || !r || !out || r->layer >= LIE_DEEPSEEK41_LAYERS ||
        catalog->abi_version != LIE_DEEPSEEK41_GGUF_ABI || catalog->struct_bytes != sizeof(*catalog) ||
        catalog->config.hidden != LIE_DEEPSEEK41_HIDDEN ||
        catalog->config.experts != LIE_DEEPSEEK41_EXPERTS ||
        catalog->config.experts_per_token != LIE_DEEPSEEK41_EXPERTS_PER_TOKEN ||
        catalog->config.routed_scaling != LIE_DEEPSEEK41_ROUTED_SCALE || !catalog->config.norm_topk_prob)
        return false;
    const lie_deepseek41_layer_tensors *l = &catalog->layers[r->layer];
    const lie_deepseek41_router_weight_view view = {
        l->ffn_norm.info, l->ffn_gate_inp.info,
        r->visual_bias ? l->ffn_exp_probs_vl.info : l->ffn_exp_probs_b.info
    };
    if (!f32_weight(view.norm, LIE_DEEPSEEK41_HIDDEN, 0) ||
        !f32_weight(view.gate, LIE_DEEPSEEK41_HIDDEN, LIE_DEEPSEEK41_EXPERTS) ||
        !f32_weight(view.bias, LIE_DEEPSEEK41_EXPERTS, 0))
        return false;
    *out = view;
    return true;
}

bool lie_deepseek41_router_bind(const lie_deepseek41_gguf_catalog *catalog,
    const lie_deepseek41_router_request *r, const lie_deepseek41_router_buffers *b,
    lie_deepseek41_router_plan *out) {
    lie_deepseek41_router_weight_view view;
    if (!b || !out || !lie_deepseek41_router_weights_view(catalog, r, &view))
        return false;
    const lie_deepseek41_router_plan plan = {
        .normalize = {LIE_DEEPSEEK41_HIDDEN, r->rows, true, true},
        .project = {LIE_DEEPSEEK41_HIDDEN, LIE_DEEPSEEK41_EXPERTS, r->rows, 1u, LIE_GGUF_F32, false},
        .select = {(r->rows + 3u) / 4u, 1u, 1u, 128u}
    };
    lie_deepseek41_dense_plan gate;
    if (!lie_deepseek41_dense_plan_make(&plan.project, &gate))
        return false;
    const size_t picked = (size_t)r->rows * LIE_DEEPSEEK41_EXPERTS_PER_TOKEN;
    const lie_deepseek41_device_span spans[] = {
        b->collapsed, b->norm_weight, b->gate, b->bias,
        b->normalized, b->logits, b->selected, b->weights
    };
    const size_t need[] = {
        gate.input_bytes, (size_t)view.norm->data_bytes, gate.weight_bytes, (size_t)view.bias->data_bytes,
        gate.input_bytes, gate.output_bytes, picked * sizeof(int32_t), picked * sizeof(float)
    };
    const size_t f32 = _Alignof(float);
    const size_t align[] = {f32, f32, f32, f32, f32, f32, _Alignof(int32_t), f32};
    if (!lie_deepseek41_spans_valid(spans, need, align, sizeof(spans) / sizeof(*spans)))
        return false;
    *out = plan;
    return true;
}
