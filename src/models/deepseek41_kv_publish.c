/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_kv_publish.h"
#include "deepseek41_device_internal.h"

bool lie_deepseek41_kv_publish_plan_make(const lie_deepseek41_kv_publish_request *r,
    lie_deepseek41_kv_publish_plan *out) {
    const size_t latent = LIE_DEEPSEEK41_HEAD_WIDTH * sizeof(float);
    const size_t index = LIE_DEEPSEEK41_INDEX_WIDTH * sizeof(float);
    if (!r || !out || (r->ratio != 1u && r->ratio != 2u) || !r->rows || r->rows > 8192u ||
        r->start >= LIE_DEEPSEEK41_PHYSICAL_CONTEXT ||
        r->rows > LIE_DEEPSEEK41_PHYSICAL_CONTEXT - r->start)
        return false;
    const uint32_t first = r->start / r->ratio;
    const uint32_t frontier = (r->start + r->rows) / r->ratio;
    const uint32_t published = frontier - first;
    lie_deepseek41_kv_publish_plan p = {
        .first = first, .rows = published, .frontier = frontier,
        .projected_bytes = r->rows * latent
    };
    if (r->ratio == 2u) {
        p.score_bytes = p.projected_bytes;
        p.carry_bytes = latent;
    }
    if (published) {
        p.latent_bytes = published * latent;
        p.index_bytes = published * index;
        p.norm_bytes = latent;
        p.projection_bytes = (size_t)LIE_DEEPSEEK41_HEAD_WIDTH * LIE_DEEPSEEK41_INDEX_WIDTH * sizeof(uint16_t);
        p.index_norm_bytes = index;
        p.latent_offset = first * latent;
        p.index_offset = first * index;
        p.compressed_cache_bytes = frontier * latent;
        p.index_cache_bytes = frontier * index;
    }
    *out = p;
    return true;
}

bool lie_deepseek41_kv_publish_bind(const lie_deepseek41_kv_publish_request *r,
    const lie_deepseek41_kv_publish_buffers *b, lie_deepseek41_kv_publish_plan *out) {
    lie_deepseek41_kv_publish_plan p;
    if (!b || !out || !lie_deepseek41_kv_publish_plan_make(r, &p))
        return false;
    const lie_deepseek41_device_span spans[] = {
        b->projected_kv, b->projected_scores, b->previous_kv, b->previous_scores, b->latent,
        b->index_keys, b->latent_norm, b->index_projection, b->index_norm,
        b->compressed_cache, b->index_cache
    };
    const size_t need[] = {
        p.projected_bytes, p.score_bytes, p.carry_bytes, p.carry_bytes, p.latent_bytes,
        p.index_bytes, p.norm_bytes, p.projection_bytes, p.index_norm_bytes,
        p.compressed_cache_bytes, p.index_cache_bytes
    };
    const size_t f32 = _Alignof(float);
    const size_t alignment[] = {
        f32, f32, f32, f32, f32, f32, f32, _Alignof(uint16_t), f32, 16u, 16u
    };
    if (!lie_deepseek41_spans_valid(spans, need, alignment, sizeof(spans) / sizeof(*spans)))
        return false;
    *out = p;
    return true;
}
