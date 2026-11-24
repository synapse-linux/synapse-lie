/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_hc_attention.h"
#include "deepseek41_attention_project_internal.h"

bool lie_deepseek41_hc_attention_bind(const lie_deepseek41_gguf_catalog *catalog,
    const lie_deepseek41_attention_layer_request *r, const lie_deepseek41_hc_attention_buffers *b,
    lie_deepseek41_hc_attention_binding *out) {
    lie_deepseek41_hc_weight_view weights;
    if (!r || !b || !out || !lie_deepseek41_hc_weights_view(catalog, r->layer, false, &weights))
        return false;
    lie_deepseek41_hc_attention_binding p = {
        .prepare = {r->rows, r->layer ? LIE_DEEPSEEK41_HC_SPLIT : LIE_DEEPSEEK41_HC_INITIAL},
        .attention = b->attention,
        .expand = {
            .residual = b->hc.residual, .split = b->hc.split, .block = b->attention.output,
            .output = b->output_residual
        }
    };
    p.attention.hidden = b->hc.collapsed;
    lie_deepseek41_hc_prepare_plan prepare;
    lie_gpu_launch_grid expand;
    const lie_deepseek41_hc_expand_request request = {.rows = r->rows};
    if (!lie_deepseek41_hc_prepare_bind(&p.prepare, &b->hc, &prepare) ||
        !lie_deepseek41_hc_expand_bind(&request, &p.expand, &expand))
        return false;
    const lie_deepseek41_device_span live[] = {
        {b->hc.residual.data, prepare.residual_bytes},
        {b->hc.prior.data, prepare.previous_bytes},
        {b->hc.flat_norm.data, prepare.residual_bytes},
        {b->hc.mix.data, prepare.split_bytes},
        {b->hc.split.data, prepare.split_bytes},
        {b->hc.weights.projection.data, (size_t)weights.projection->data_bytes},
        {b->hc.weights.scales.data, (size_t)weights.scales->data_bytes},
        {b->hc.weights.bias.data, (size_t)weights.bias->data_bytes},
        {b->output_residual.data, prepare.residual_bytes}
    };
    lie_deepseek41_attention_project_binding projection;
    if (!lie_deepseek41_attention_project_bind_live(catalog, r, &p.attention,
            live, sizeof(live) / sizeof(*live), &projection))
        return false;
    *out = p;
    return true;
}
