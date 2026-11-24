/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_session_layout.h"

static bool reserve(size_t *cursor, lie_deepseek41_session_range *out, size_t bytes) {
    const size_t mask = LIE_DEEPSEEK41_SESSION_ALIGNMENT - 1u;
    if (bytes > SIZE_MAX - mask || ((bytes + mask) & ~mask) > SIZE_MAX - *cursor)
        return false;
    *out = (lie_deepseek41_session_range){*cursor, bytes};
    *cursor += (bytes + mask) & ~mask;
    return true;
}

static size_t maximum(size_t a, size_t b) { return a > b ? a : b; }

static bool plan_kv(const lie_deepseek41_config *c, lie_deepseek41_session_layout *p) {
    for (uint32_t layer = 0; layer < LIE_DEEPSEEK41_LAYERS; ++layer) {
        lie_deepseek41_kv_layer v;
        if (!lie_deepseek41_kv_layer_make(c, layer, p->context, &v) ||
            !reserve(&p->kv_bytes, &p->ring[layer], v.ring_bytes))
            return false;
        if (v.publishes_compressed &&
            (!reserve(&p->kv_bytes, &p->kv[v.owner].latent, v.compressed_bytes) ||
             !reserve(&p->kv_bytes, &p->kv[v.owner].index, v.index_bytes) ||
             !reserve(&p->kv_bytes, &p->kv[v.owner].previous, v.carry_bytes) ||
             !reserve(&p->kv_bytes, &p->kv[v.owner].previous_scores, v.carry_bytes)))
            return false;
    }
    return true;
}

/* One scratch block for the worst index slice and the persistent batch mask.
 * Test singleton decode as well, because it sorts short rows by score. */
static bool index_sizes(const lie_deepseek41_config *c, uint32_t context, uint32_t rows,
    lie_deepseek41_index_batch_plan *max) {
    for (uint32_t i = 0; i < LIE_DEEPSEEK41_INDEX_SOURCE_COUNT; ++i) {
        const uint32_t layer = c->index_source_layers[i];
        if (layer >= LIE_DEEPSEEK41_LAYERS)
            return false;
        const uint32_t ratio = c->compression_ratios[layer];
        const uint32_t last_slice = rows < LIE_DEEPSEEK41_INDEX_BATCH_ROWS ? rows : LIE_DEEPSEEK41_INDEX_BATCH_ROWS;
        const uint32_t candidates[] = {1u, rows, last_slice};
        for (uint32_t mode = 0; mode < sizeof(candidates) / sizeof(*candidates); ++mode) {
            const uint32_t take = candidates[mode];
            if (!ratio)
                return false;
            const uint32_t visible = context / ratio;
            if (!visible)
                continue;
            const lie_deepseek41_index_select_request r = {
                .rows = {visible, take, context - take, ratio}, .layer = layer,
                .mask_stride = (context + LIE_DEEPSEEK41_CANDIDATE_BLOCK - 1u) / LIE_DEEPSEEK41_CANDIDATE_BLOCK,
                .prefill = mode != 0u
            };
            lie_deepseek41_index_batch_plan v;
            if (!lie_deepseek41_index_batch_plan_make(&r, &v))
                return false;
            max->score_bytes = maximum(max->score_bytes, v.score_bytes);
            max->block_score_bytes = maximum(max->block_score_bytes, v.block_score_bytes);
            max->mask_bytes = maximum(max->mask_bytes, v.mask_bytes);
            max->scratch_bytes = maximum(max->scratch_bytes, v.scratch_bytes);
        }
    }
    return true;
}

bool lie_deepseek41_session_layout_make(const lie_deepseek41_config *c, uint32_t context,
    uint32_t rows, uint32_t readout_rows, uint32_t routes, lie_deepseek41_session_layout *out) {
    if (!c || !out || !rows || rows > 8192u || rows > context || !readout_rows || readout_rows > rows ||
        routes > rows * LIE_DEEPSEEK41_EXPERTS_PER_TOKEN ||
        c->hidden != LIE_DEEPSEEK41_HIDDEN || c->vocabulary != LIE_DEEPSEEK41_VOCABULARY ||
        c->hyper_connections != LIE_DEEPSEEK41_HC_CHANNELS || c->attention_heads != LIE_DEEPSEEK41_HEADS ||
        c->expert_width != LIE_DEEPSEEK41_EXPERT_WIDTH || c->query_rank != 1280u ||
        c->output_rank != 1024u || c->output_groups != LIE_DEEPSEEK41_OUTPUT_GROUPS)
        return false;
    lie_deepseek41_session_layout p = {
        .context = context, .max_rows = rows, .max_readout_rows = readout_rows, .routed_capacity = routes
    };
    lie_deepseek41_routed_plan routed;
    lie_deepseek41_engram_stage_plan engram;
    lie_deepseek41_index_batch_plan index = {0};
    if (!plan_kv(c, &p) || !index_sizes(c, context, rows, &index) ||
        !lie_deepseek41_engram_stage_plan_make(rows, &engram) ||
        !(routes ? lie_deepseek41_routed_window_storage(rows, routes, &routed)
                 : lie_deepseek41_routed_plan_make(rows, &routed)))
        return false;

    const size_t flat = (size_t)rows * LIE_DEEPSEEK41_HIDDEN * sizeof(float);
    const size_t residual = flat * LIE_DEEPSEEK41_HC_CHANNELS;
    const size_t split = (size_t)rows * LIE_DEEPSEEK41_HC_SPLIT_WIDTH * sizeof(float);
    const size_t selected = (size_t)rows * LIE_DEEPSEEK41_POSITION_TOPK * sizeof(uint32_t);
    const size_t head_row = LIE_DEEPSEEK41_HEAD_WIDTH * sizeof(float);
    const size_t heads = rows * head_row * LIE_DEEPSEEK41_HEADS;
    const size_t middle = (size_t)rows * LIE_DEEPSEEK41_EXPERT_WIDTH * sizeof(float);
    size_t cursor = 0;
#define PUT(field, bytes) if (!reserve(&cursor, &p.field, (bytes))) return false
    PUT(common.tokens, (size_t)rows * sizeof(int32_t));
    PUT(common.residual, residual);
    PUT(common.after_attention, residual);
    PUT(common.attention_split, split);
    PUT(common.ffn_split, split);
    PUT(common.flat_norm, residual);
    PUT(common.mix, split);
    PUT(common.collapsed, flat);
    PUT(common.normalized, flat);
    PUT(common.selected, selected);
    PUT(common.block_mask, index.mask_bytes);
    const size_t common_end = cursor;

    PUT(attention.query_rank, (size_t)rows * c->query_rank * sizeof(float));
    PUT(attention.low, (size_t)rows * c->output_rank * c->output_groups * sizeof(float));
    PUT(attention.block, flat);
    PUT(attention.query, heads);
    PUT(attention.output, heads);
    PUT(attention.sorted, selected);
    PUT(attention.raw, rows * head_row);
    PUT(attention.prefill, (rows + LIE_DEEPSEEK41_RAW_WINDOW - 1u) * head_row);
    PUT(attention.compressor_kv, rows * head_row);
    PUT(attention.compressor_score, rows * head_row);
    PUT(attention.latent, rows * head_row);
    PUT(attention.index_keys, (size_t)rows * LIE_DEEPSEEK41_INDEX_WIDTH * sizeof(float));
    PUT(attention.index_queries, (size_t)rows * LIE_DEEPSEEK41_INDEX_HEADS * LIE_DEEPSEEK41_INDEX_WIDTH * sizeof(float));
    PUT(attention.index_weights, (size_t)rows * LIE_DEEPSEEK41_INDEX_HEADS * sizeof(float));
    PUT(attention.scores, index.score_bytes);
    PUT(attention.block_scores, index.block_score_bytes);
    PUT(attention.index_scratch, index.scratch_bytes);
    p.scratch_bytes = cursor;

    cursor = common_end;
    PUT(ffn.logits, (size_t)rows * LIE_DEEPSEEK41_EXPERTS * sizeof(float));
    PUT(ffn.selected, (size_t)rows * LIE_DEEPSEEK41_EXPERTS_PER_TOKEN * sizeof(int32_t));
    PUT(ffn.weights, routed.weight_bytes);
    PUT(ffn.gate, middle);
    PUT(ffn.up, middle);
    PUT(ffn.middle, middle);
    PUT(ffn.shared, flat);
    PUT(ffn.slots, routed.slot_bytes);
    PUT(ffn.input_q8, routed.input_q8_bytes);
    PUT(ffn.routed_middle, routed.middle_bytes);
    PUT(ffn.routed_output, routed.output_bytes);
    PUT(ffn.lane_carry, routed.carry_bytes);
    p.scratch_bytes = maximum(p.scratch_bytes, cursor);

    cursor = common_end;
    PUT(engram.rows, engram.bytes[LIE_ENGRAM_EMBEDDINGS]);
    PUT(engram.projected, engram.bytes[LIE_ENGRAM_PROJECTED]);
    PUT(engram.half_input, engram.bytes[LIE_ENGRAM_HALF_INPUT]);
    p.scratch_bytes = maximum(p.scratch_bytes, cursor);

    cursor = common_end;
    PUT(logits, (size_t)readout_rows * LIE_DEEPSEEK41_VOCABULARY * sizeof(float));
    p.scratch_bytes = maximum(p.scratch_bytes, cursor);
#undef PUT
    *out = p;
    return true;
}
