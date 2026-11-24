/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_attention_layer.h"
#include "deepseek41_device_internal.h"

bool lie_deepseek41_attention_layer_bind(const lie_deepseek41_config *c,
    const lie_deepseek41_attention_layer_request *r, const lie_deepseek41_attention_layer_buffers *b,
    lie_deepseek41_attention_layer_binding *out) {
    lie_deepseek41_attention_layer_binding p = {0};
    if (!r || !b || !out || !lie_deepseek41_attention_layer_plan_make(
            c, r->layer, r->context, r->start, r->rows, r->heads, r->prefill, &p.layer))
        return false;

    lie_deepseek41_kv_raw_plan raw;
    lie_deepseek41_kv_publish_plan compressed = {0};
    if (!lie_deepseek41_kv_raw_bind(&p.layer.raw, &b->raw, &raw) ||
        (p.layer.publish.rows && !lie_deepseek41_kv_publish_bind(&p.layer.publish, &b->publish, &compressed)))
        return false;

    const lie_deepseek41_attention_request *attention = &p.layer.attention;
    p.attention_buffers = (lie_deepseek41_attention_buffers){
        .queries = b->query, .raw_kv = r->prefill ? b->raw.prefill : b->raw.ring,
        .compressed_kv = b->publish.compressed_cache, .selected = b->select.selected,
        .sinks = b->sinks, .output = b->output, .sorted = b->sorted
    };
    lie_deepseek41_attention_plan attn;
    if (!lie_deepseek41_attention_bind(attention, &p.attention_buffers, &attn))
        return false;

    lie_deepseek41_index_batch_plan index = {0};
    if (p.layer.refresh_selection) {
        p.index = (lie_deepseek41_index_select_request){
            .rows = {attention->compressed_rows, r->rows, r->start, attention->ratio},
            .layer = r->layer,
            .mask_stride = (r->context + LIE_DEEPSEEK41_CANDIDATE_BLOCK - 1u) /
                           LIE_DEEPSEEK41_CANDIDATE_BLOCK,
            .prefill = r->prefill
        };
        p.index_buffers = (lie_deepseek41_index_batch_buffers){
            .queries = b->index_queries, .weights = b->index_weights,
            .keys = b->publish.index_cache, .select = b->select
        };
        if (!lie_deepseek41_index_batch_bind(&p.index, &p.index_buffers, &index) ||
            index.ids_per_row != attention->selected_stride)
            return false;
    }

    const lie_deepseek41_device_span spans[] = {
        b->query, b->output, b->sinks, b->sorted, b->raw.projected, b->raw.ring, b->raw.prefill,
        b->publish.compressed_cache, b->publish.index_cache, b->publish.projected_kv,
        b->publish.projected_scores, b->publish.previous_kv, b->publish.previous_scores,
        b->publish.latent, b->publish.index_keys, b->publish.latent_norm,
        b->publish.index_projection, b->publish.index_norm,
        b->select.selected, b->select.block_mask, b->select.scores, b->select.block_scores,
        b->select.scratch, b->index_queries, b->index_weights
    };
    const size_t need[] = {
        attn.query_bytes, attn.query_bytes, attn.sink_bytes, attn.sorted_bytes,
        raw.projected_bytes, raw.ring_bytes, raw.prefill_bytes, attn.compressed_bytes,
        compressed.index_cache_bytes ? compressed.index_cache_bytes : index.key_bytes,
        compressed.projected_bytes, compressed.score_bytes, compressed.carry_bytes,
        compressed.carry_bytes, compressed.latent_bytes, compressed.index_bytes,
        compressed.norm_bytes, compressed.projection_bytes, compressed.index_norm_bytes,
        attn.selected_bytes, index.mask_bytes, index.score_bytes, index.block_score_bytes,
        index.scratch_bytes, index.query_bytes, index.weight_bytes
    };
    /* Substage checks already enforced the actual alignments on each span. */
    if (!lie_deepseek41_spans_valid(spans, need, NULL, sizeof(spans) / sizeof(*spans)))
        return false;

    p.query_rope = (lie_deepseek41_rope_request){
        LIE_DEEPSEEK41_HEAD_WIDTH, r->heads, r->rows, r->start, 1, p.layer.layer.ratio != 0,
        false, false
    };
    p.output_rope = p.query_rope;
    p.output_rope.inverse = true;
    p.output_rope.round_before_rotation = true;
    lie_deepseek41_rope_plan rope;
    if (!lie_deepseek41_rope_plan_make(&p.output_rope, &rope))
        return false;
    *out = p;
    return true;
}
