/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_hc.h"
#include "deepseek41_device_internal.h"

static const uint32_t width = LIE_DEEPSEEK41_HIDDEN;
static const uint32_t channels = LIE_DEEPSEEK41_HC_CHANNELS;
static const uint32_t lanes = LIE_DEEPSEEK41_HC_SPLIT_WIDTH;

static bool tensor_matches(const lie_gguf_tensor_info *t, uint32_t type,
                           uint32_t inputs, uint32_t outputs, uint64_t bytes) {
    return t && t->type == type && t->rank == (outputs ? 2u : 1u) &&
           t->dimensions[0] == inputs && (!outputs || t->dimensions[1] == outputs) &&
           t->data_bytes == bytes;
}

bool lie_deepseek41_hc_weights_view(const lie_deepseek41_gguf_catalog *catalog, uint32_t layer,
    bool feedforward, lie_deepseek41_hc_weight_view *out) {
    if (!catalog || !out || layer >= LIE_DEEPSEEK41_LAYERS ||
        catalog->abi_version != LIE_DEEPSEEK41_GGUF_ABI ||
        catalog->struct_bytes != sizeof(*catalog) ||
        catalog->config.hyper_connections != channels ||
        catalog->config.hidden != width ||
        catalog->config.sinkhorn_iterations != LIE_DEEPSEEK41_HC_SINKHORN_ITERATIONS)
        return false;
    const lie_deepseek41_layer_tensors *l = &catalog->layers[layer];
    const lie_deepseek41_hc_weight_view view = feedforward
        ? (lie_deepseek41_hc_weight_view){l->hc_ffn_fn.info, l->hc_ffn_scale.info, l->hc_ffn_base.info}
        : (lie_deepseek41_hc_weight_view){l->hc_attn_fn.info, l->hc_attn_scale.info, l->hc_attn_base.info};
    if (!tensor_matches(view.projection, LIE_GGUF_F16, channels * width, lanes,
                        (uint64_t)channels * width * lanes * sizeof(uint16_t)) ||
        !tensor_matches(view.scales, LIE_GGUF_F32, 3, 0, 3u * sizeof(float)) ||
        !tensor_matches(view.bias, LIE_GGUF_F32, lanes, 0, lanes * sizeof(float)))
        return false;
    *out = view;
    return true;
}

static bool geometry(uint32_t rows, size_t *flat, size_t *residual, size_t *split,
                     lie_gpu_launch_grid *grid) {
    const uint32_t threads = 256u;
    if (!rows || rows > 65535u || rows > SIZE_MAX / sizeof(float) / channels / width)
        return false;
    const uint32_t values = rows * width;
    *flat = (size_t)values * sizeof(float);
    *residual = *flat * channels;
    *split = (size_t)rows * lanes * sizeof(float);
    *grid = (lie_gpu_launch_grid){(values + threads - 1u) / threads, 1, 1, threads};
    return true;
}

static bool prior_stride(lie_deepseek41_hc_previous previous, uint32_t *stride) {
    switch (previous) {
    case LIE_DEEPSEEK41_HC_INITIAL: *stride = 0u; return true;
    case LIE_DEEPSEEK41_HC_PRE_ONLY: *stride = channels; return true;
    case LIE_DEEPSEEK41_HC_SPLIT: *stride = lanes; return true;
    default: return false;
    }
}

bool lie_deepseek41_hc_collapse_bind(const lie_deepseek41_hc_prepare_request *r,
    const lie_deepseek41_hc_collapse_buffers *b, lie_deepseek41_hc_collapse_plan *out) {
    size_t flat, residual, split;
    lie_deepseek41_hc_collapse_plan p;
    if (!r || !b || !out || !geometry(r->rows, &flat, &residual, &split, &p.grid) ||
        !prior_stride(r->previous, &p.prior_stride))
        return false;
    const lie_deepseek41_device_span spans[] = {b->residual, b->prior, b->collapsed};
    const size_t need[] = {residual, (size_t)r->rows * p.prior_stride * sizeof(float), flat};
    const size_t align[] = {_Alignof(float), _Alignof(float), _Alignof(float)};
    if (!lie_deepseek41_spans_valid(spans, need, align, 3u))
        return false;
    *out = p;
    return true;
}

bool lie_deepseek41_hc_prepare_bind(const lie_deepseek41_hc_prepare_request *r,
    const lie_deepseek41_hc_prepare_buffers *b, lie_deepseek41_hc_prepare_plan *out) {
    lie_deepseek41_hc_prepare_plan p;
    if (!r || !b || !out || !geometry(r->rows, &p.flat_bytes, &p.residual_bytes, &p.split_bytes, &p.collapse))
        return false;
    if (!prior_stride(r->previous, &p.previous_stride))
        return false;
    p.previous_bytes = (size_t)r->rows * p.previous_stride * sizeof(float);
    p.split = (lie_gpu_launch_grid){(r->rows + 255u) / 256u, 1u, 1u, 256u};
    const lie_deepseek41_device_span spans[] = {
        b->residual, b->prior, b->flat_norm, b->mix, b->split, b->collapsed,
        b->weights.projection, b->weights.scales, b->weights.bias
    };
    const size_t need[] = {
        p.residual_bytes, p.previous_bytes, p.residual_bytes, p.split_bytes, p.split_bytes,
        p.flat_bytes, channels * width * lanes * sizeof(uint16_t), 3u * sizeof(float),
        lanes * sizeof(float)
    };
    const size_t f32 = _Alignof(float);
    const size_t align[] = {f32, f32, f32, f32, f32, f32, _Alignof(uint16_t), f32, f32};
    if (!lie_deepseek41_spans_valid(spans, need, align, sizeof(spans) / sizeof(*spans)))
        return false;
    *out = p;
    return true;
}

bool lie_deepseek41_hc_expand_bind(const lie_deepseek41_hc_expand_request *r,
    const lie_deepseek41_hc_expand_buffers *b, lie_gpu_launch_grid *out) {
    size_t flat, residual, split;
    lie_gpu_launch_grid grid;
    if (!r || !b || !out || (r->round_sum && !r->add) ||
        !geometry(r->rows, &flat, &residual, &split, &grid))
        return false;
    const lie_deepseek41_device_span spans[] = {b->residual, b->split, b->block, b->add, b->output};
    const size_t need[] = {residual, split, flat, r->add ? flat : 0u, residual};
    const size_t f32 = _Alignof(float);
    const size_t align[] = {f32, f32, f32, f32, f32};
    if (!lie_deepseek41_spans_valid(spans, need, align, sizeof(spans) / sizeof(*spans)))
        return false;
    *out = grid;
    return true;
}
