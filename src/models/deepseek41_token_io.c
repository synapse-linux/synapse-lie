/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_token_io.h"
#include "deepseek41_device_internal.h"

static const uint32_t width = LIE_DEEPSEEK41_HIDDEN;
static const uint32_t vocabulary = LIE_DEEPSEEK41_VOCABULARY;

static bool weight_matches(const lie_gguf_tensor_info *t, uint32_t type, uint32_t rows, uint64_t bytes) {
    return t && t->type == type && t->rank == (rows ? 2u : 1u) && t->dimensions[0] == width &&
           (!rows || t->dimensions[1] == rows) && t->data_bytes == bytes;
}

bool lie_deepseek41_token_weights_view(const lie_deepseek41_gguf_catalog *c, lie_deepseek41_token_weight_view *out) {
    if (!c || !out || c->abi_version != LIE_DEEPSEEK41_GGUF_ABI || c->struct_bytes != sizeof(*c) ||
        c->config.hidden != width || c->config.vocabulary != vocabulary ||
        c->config.hyper_connections != LIE_DEEPSEEK41_HC_CHANNELS)
        return false;
    const lie_deepseek41_token_weight_view v = {c->token_embedding.info, c->output_norm.info, c->output.info};
    const lie_deepseek41_dense_request project = {width, vocabulary, 1u, 1u, LIE_GGUF_Q8_0, false};
    lie_deepseek41_dense_plan p;
    if (!lie_deepseek41_dense_plan_make(&project, &p) ||
        !weight_matches(v.embedding, LIE_GGUF_F16, vocabulary, (uint64_t)vocabulary * width * sizeof(uint16_t)) ||
        !weight_matches(v.norm, LIE_GGUF_F32, 0u, width * sizeof(float)) ||
        !weight_matches(v.head, project.type, vocabulary, p.weight_bytes))
        return false;
    *out = v;
    return true;
}

bool lie_deepseek41_embed_bind(const lie_deepseek41_gguf_catalog *c,
    const lie_deepseek41_embed_request *r, const lie_deepseek41_embed_buffers *b, lie_gpu_launch_grid *out) {
    lie_deepseek41_token_weight_view weights;
    if (!r || !b || !out || !r->rows || r->rows > 65535u || !lie_deepseek41_token_weights_view(c, &weights))
        return false;
    const uint64_t bytes = (uint64_t)r->rows * width * sizeof(float);
    if (bytes > SIZE_MAX / LIE_DEEPSEEK41_HC_CHANNELS)
        return false;
    const lie_deepseek41_device_span spans[] = {b->tokens, b->embedding, b->visual_rows, b->residual};
    const size_t need[] = {
        r->visual ? 0u : (size_t)r->rows * sizeof(int32_t),
        r->visual ? 0u : (size_t)weights.embedding->data_bytes,
        r->visual ? (size_t)bytes : 0u,
        (size_t)bytes * LIE_DEEPSEEK41_HC_CHANNELS
    };
    const size_t align[] = {_Alignof(int32_t), _Alignof(uint16_t), _Alignof(float), _Alignof(float)};
    if (!lie_deepseek41_spans_valid(spans, need, align, 4u))
        return false;
    const uint32_t cells = r->rows * width;
    *out = (lie_gpu_launch_grid){(cells + 255u) / 256u, 1u, 1u, 256u};
    return true;
}

bool lie_deepseek41_readout_bind(const lie_deepseek41_gguf_catalog *c,
    const lie_deepseek41_readout_request *r, const lie_deepseek41_readout_buffers *b, lie_deepseek41_readout_plan *out) {
    lie_deepseek41_token_weight_view v;
    if (!r || !b || !out || r->pre == LIE_DEEPSEEK41_HC_INITIAL || !lie_deepseek41_token_weights_view(c, &v))
        return false;
    const lie_deepseek41_readout_plan p = {
        .collapse = {r->rows, r->pre}, .normalize = {width, r->rows, true, true},
        .project = {width, vocabulary, r->rows, 1u, LIE_GGUF_Q8_0, false}
    };
    lie_deepseek41_hc_collapse_plan collapse;
    lie_deepseek41_dense_plan projection;
    if (!lie_deepseek41_hc_collapse_bind(&p.collapse, &b->hc, &collapse) ||
        !lie_deepseek41_dense_plan_make(&p.project, &projection))
        return false;
    const lie_deepseek41_device_span spans[] = {
        b->hc.residual, b->hc.prior, b->hc.collapsed, b->norm, b->head, b->normalized, b->logits
    };
    const size_t need[] = {
        projection.input_bytes * LIE_DEEPSEEK41_HC_CHANNELS,
        (size_t)r->rows * collapse.prior_stride * sizeof(float), projection.input_bytes,
        (size_t)v.norm->data_bytes, projection.weight_bytes, projection.input_bytes, projection.output_bytes
    };
    const size_t f32 = _Alignof(float);
    const size_t align[] = {f32, f32, f32, f32, projection.weight_alignment, f32, f32};
    if (!lie_deepseek41_spans_valid(spans, need, align, sizeof(spans) / sizeof(*spans)))
        return false;
    *out = p;
    return true;
}
