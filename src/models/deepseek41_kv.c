/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_kv.h"
#include "deepseek41_device_internal.h"

static const uint32_t window = LIE_DEEPSEEK41_RAW_WINDOW;
static const size_t vector_bytes = LIE_DEEPSEEK41_HEAD_WIDTH * sizeof(float);

bool lie_deepseek41_kv_layer_make(const lie_deepseek41_config *c, uint32_t layer,
    uint32_t context, lie_deepseek41_kv_layer *out) {
    if (!c || !out || c->abi_version != LIE_DEEPSEEK41_CONFIG_ABI ||
        c->struct_bytes != sizeof(*c) || c->layers != LIE_DEEPSEEK41_LAYERS ||
        c->context != LIE_DEEPSEEK41_PHYSICAL_CONTEXT || !context || context > c->context ||
        c->head_dim != LIE_DEEPSEEK41_HEAD_WIDTH || c->index_head_dim != LIE_DEEPSEEK41_INDEX_WIDTH ||
        c->sliding_window != window || layer >= c->layers)
        return false;
    lie_deepseek41_kv_layer p = {
        .ratio = c->compression_ratios[layer], .owner = UINT32_MAX, .index_layer = UINT32_MAX,
        .ring_bytes = window * vector_bytes
    };
    if (p.ratio > 2u)
        return false;
    if (p.ratio) {
        for (uint32_t i = 0; i < LIE_DEEPSEEK41_KV_SOURCE_COUNT; ++i)
            if (c->kv_source_layers[i] <= layer)
                p.owner = i;
        for (uint32_t i = 0; i < LIE_DEEPSEEK41_INDEX_SOURCE_COUNT; ++i)
            if (c->index_source_layers[i] <= layer)
                p.index_layer = c->index_source_layers[i];
        if (p.owner == UINT32_MAX || p.index_layer == UINT32_MAX ||
            c->compression_ratios[c->kv_source_layers[p.owner]] != p.ratio)
            return false;
        p.publishes_compressed = c->kv_source_layers[p.owner] == layer;
        p.selects_indices = p.index_layer == layer;
        p.compressed_capacity = context / p.ratio;
        p.compressed_bytes = (size_t)p.compressed_capacity * vector_bytes;
        p.index_bytes = (size_t)p.compressed_capacity * LIE_DEEPSEEK41_INDEX_WIDTH * sizeof(float);
        p.carry_bytes = p.ratio == 2u ? vector_bytes : 0;
    }
    *out = p;
    return true;
}

static uint32_t smaller(uint32_t a, uint32_t b) { return a < b ? a : b; }

static lie_deepseek41_kv_copy copy(uint32_t source, uint32_t destination, uint32_t rows) {
    return (lie_deepseek41_kv_copy){
        source * vector_bytes, destination * vector_bytes, rows * vector_bytes
    };
}

bool lie_deepseek41_kv_raw_plan_make(const lie_deepseek41_kv_raw_request *r,
    lie_deepseek41_kv_raw_plan *out) {
    if (!r || !out || !r->rows || (!r->prefill && r->rows != 1u) ||
        r->start >= LIE_DEEPSEEK41_PHYSICAL_CONTEXT ||
        r->rows > LIE_DEEPSEEK41_PHYSICAL_CONTEXT - r->start)
        return false;

    const uint32_t previous = smaller(r->start, window - 1u);
    const uint32_t ring_start = (r->start - previous) % window;
    const uint32_t visible = previous + r->rows;
    lie_deepseek41_kv_raw_plan p = {
        .projected_bytes = r->rows * vector_bytes, .ring_bytes = window * vector_bytes,
        .visible_rows = visible
    };
    if (r->prefill) {
        const uint32_t first = smaller(previous, window - ring_start);
        const uint32_t kept = smaller(visible, window);
        const uint32_t dest = (r->start + r->rows - kept) % window;
        const uint32_t final_first = smaller(kept, window - dest);
        const uint32_t keep_from = visible - kept;

        p.prefill_bytes = visible * vector_bytes;
        p.visible_capacity = visible;
        p.read_ring[0] = copy(ring_start, 0, first);
        p.read_ring[1] = copy(0, first, previous - first);
        p.publish_projected = copy(0, previous, r->rows);
        p.write_ring[0] = copy(keep_from, dest, final_first);
        p.write_ring[1] = copy(keep_from + final_first, 0, kept - final_first);
    } else {
        p.visible_capacity = window;
        p.visible_start = ring_start;
        p.publish_projected = copy(0, r->start % window, 1);
    }
    *out = p;
    return true;
}

bool lie_deepseek41_kv_raw_bind(const lie_deepseek41_kv_raw_request *r,
    const lie_deepseek41_kv_raw_buffers *b, lie_deepseek41_kv_raw_plan *out) {
    lie_deepseek41_kv_raw_plan p;
    if (!b || !out || !lie_deepseek41_kv_raw_plan_make(r, &p))
        return false;
    const lie_deepseek41_device_span spans[] = {b->projected, b->ring, b->prefill};
    const size_t need[] = {p.projected_bytes, p.ring_bytes, p.prefill_bytes};
    const size_t alignment[] = {16u, 16u, 16u};
    if (!lie_deepseek41_spans_valid(spans, need, alignment, 3u))
        return false;
    *out = p;
    return true;
}

bool lie_deepseek41_attention_layer_plan_make(const lie_deepseek41_config *config,
    uint32_t layer, uint32_t context, uint32_t start, uint32_t rows,
    uint32_t heads, bool prefill, lie_deepseek41_attention_layer_plan *out) {
    lie_deepseek41_attention_layer_plan plan = {0};
    if (!out || !lie_deepseek41_kv_layer_make(config, layer, context, &plan.layer) ||
        start >= context || !rows || rows > context - start)
        return false;
    const uint32_t ratio = plan.layer.ratio;
    const uint32_t compressed = ratio ? (start + rows) / ratio : 0;
    const uint32_t top = LIE_DEEPSEEK41_POSITION_TOPK;
    const uint32_t selected = prefill ? (compressed >= top ? top : 0) : smaller(compressed, top);
    plan.raw = (lie_deepseek41_kv_raw_request){start, rows, prefill, ratio != 0};
    lie_deepseek41_kv_raw_plan raw;
    if (!lie_deepseek41_kv_raw_plan_make(&plan.raw, &raw))
        return false;
    if (plan.layer.publishes_compressed) {
        plan.publish = (lie_deepseek41_kv_publish_request){start, rows, ratio};
        lie_deepseek41_kv_publish_plan publication;
        if (!lie_deepseek41_kv_publish_plan_make(&plan.publish, &publication))
            return false;
    }
    plan.attention = (lie_deepseek41_attention_request){
        .start = start, .rows = rows, .heads = heads, .raw_rows = raw.visible_rows,
        .raw_capacity = raw.visible_capacity, .raw_ring_start = raw.visible_start,
        .compressed_rows = compressed, .ratio = ratio, .selected_stride = selected,
        .prefill = prefill
    };
    lie_deepseek41_attention_plan attention;
    if (!lie_deepseek41_attention_plan_make(&plan.attention, &attention))
        return false;
    plan.refresh_selection = selected && plan.layer.selects_indices;
    *out = plan;
    return true;
}
