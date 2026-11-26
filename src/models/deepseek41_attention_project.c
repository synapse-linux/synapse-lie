/* SPDX-License-Identifier: MIT */
#include "deepseek41_attention_project_internal.h"
#include "deepseek41_device_internal.h"

static const size_t tensor_offsets[LIE_DEEPSEEK41_ATTN_WEIGHT_COUNT] = {
    offsetof(lie_deepseek41_layer_tensors, attn_norm),
    offsetof(lie_deepseek41_layer_tensors, attn_q_a),
    offsetof(lie_deepseek41_layer_tensors, attn_q_a_norm),
    offsetof(lie_deepseek41_layer_tensors, attn_q_b),
    offsetof(lie_deepseek41_layer_tensors, attn_kv),
    offsetof(lie_deepseek41_layer_tensors, attn_kv_a_norm),
    offsetof(lie_deepseek41_layer_tensors, attn_compressor_kv),
    offsetof(lie_deepseek41_layer_tensors, attn_compressor_gate),
    offsetof(lie_deepseek41_layer_tensors, attn_compressor_norm),
    offsetof(lie_deepseek41_layer_tensors, indexer_attn_k),
    offsetof(lie_deepseek41_layer_tensors, indexer_k_norm),
    offsetof(lie_deepseek41_layer_tensors, indexer_attn_q_b),
    offsetof(lie_deepseek41_layer_tensors, indexer_proj),
    offsetof(lie_deepseek41_layer_tensors, attn_sinks),
    offsetof(lie_deepseek41_layer_tensors, attn_output_a),
    offsetof(lie_deepseek41_layer_tensors, attn_output_b)
};

typedef struct {
    uint32_t inputs, outputs, type;
    bool active;
} expected_tensor;

static bool weight_view(const lie_deepseek41_gguf_catalog *catalog,
    const lie_deepseek41_attention_layer_request *r, lie_deepseek41_attention_weight_view *out,
    lie_deepseek41_attention_layer_plan *layer) {
    if (!catalog || !r || !out || catalog->abi_version != LIE_DEEPSEEK41_GGUF_ABI ||
        catalog->struct_bytes != sizeof(*catalog))
        return false;
    const lie_deepseek41_config *c = &catalog->config;
    const uint32_t h = c->hidden, k = c->query_rank, d = LIE_DEEPSEEK41_HEAD_WIDTH;
    const uint32_t index = LIE_DEEPSEEK41_INDEX_WIDTH, ih = LIE_DEEPSEEK41_INDEX_HEADS;
    if (h != LIE_DEEPSEEK41_HIDDEN || k != 1280u || c->output_rank != 1024u || r->heads != LIE_DEEPSEEK41_HEADS ||
        c->output_groups != LIE_DEEPSEEK41_OUTPUT_GROUPS ||
        !lie_deepseek41_attention_layer_plan_make(c, r->layer, r->context, r->start,
                                                  r->rows, r->heads, r->prefill, layer))
        return false;
    const uint32_t groups = c->output_groups, low = groups * c->output_rank;
    const bool publish = layer->publish.rows != 0, select = layer->refresh_selection;
    const bool compressed = publish && layer->attention.compressed_rows > r->start / layer->layer.ratio;
    const expected_tensor expected[] = {
        {h, 0, LIE_GGUF_F32, true}, {h, k, LIE_GGUF_Q8_0, true},
        {k, 0, LIE_GGUF_F32, true}, {k, d * r->heads, LIE_GGUF_Q8_0, true},
        {h, d, LIE_GGUF_Q8_0, true}, {d, 0, LIE_GGUF_F32, true},
        {h, d, LIE_GGUF_F16, publish},
        {h, d, LIE_GGUF_F16, publish && layer->layer.ratio == 2u},
        {d, 0, LIE_GGUF_F32, compressed}, {d, index, LIE_GGUF_F16, compressed},
        {index, 0, LIE_GGUF_F32, compressed}, {k, ih * index, LIE_GGUF_F16, select},
        {h, ih, LIE_GGUF_F16, select}, {r->heads, 0, LIE_GGUF_F32, true},
        {d * (r->heads / groups), low, LIE_GGUF_Q8_0, true}, {low, h, LIE_GGUF_Q8_0, true}
    };
    lie_deepseek41_attention_weight_view view = {0};
    const unsigned char *fields = (const unsigned char *)&catalog->layers[r->layer];
    for (size_t i = 0; i < LIE_DEEPSEEK41_ATTN_WEIGHT_COUNT; ++i) {
        const expected_tensor e = expected[i];
        if (!e.active)
            continue;
        const lie_deepseek41_tensor *tensor = (const lie_deepseek41_tensor *)(fields + tensor_offsets[i]);
        const lie_gguf_tensor_info *t = tensor->info;
        uint32_t block, bytes;
        if (!t || t->type != e.type || t->rank != (e.outputs ? 2u : 1u) ||
            t->dimensions[0] != e.inputs || (e.outputs && t->dimensions[1] != e.outputs) ||
            lie_gguf_type_geometry(e.type, &block, &bytes, NULL) != LIE_OK || e.inputs % block ||
            t->data_bytes != (uint64_t)(e.inputs / block) * bytes * (e.outputs ? e.outputs : 1u))
            return false;
        view.tensor[i] = t;
        view.index[i] = tensor->index;
    }
    *out = view;
    return true;
}

bool lie_deepseek41_attention_weights_view(const lie_deepseek41_gguf_catalog *catalog,
    const lie_deepseek41_attention_layer_request *r, lie_deepseek41_attention_weight_view *out) {
    lie_deepseek41_attention_layer_plan layer;
    return weight_view(catalog, r, out, &layer);
}

static bool matrix(lie_deepseek41_attention_operator *out, uint32_t rows, uint32_t groups,
    const lie_gguf_tensor_info *tensor, lie_deepseek41_device_span weight,
    lie_deepseek41_device_span input, lie_deepseek41_device_span output, bool round) {
    const lie_deepseek41_attention_operator op = {
        .request.matrix = {(uint32_t)tensor->dimensions[0], (uint32_t)tensor->dimensions[1] / groups,
                           rows, groups, tensor->type, round},
        .buffers = {input, weight, output}
    };
    lie_deepseek41_dense_plan plan;
    if (!lie_deepseek41_dense_bind(&op.request.matrix, &op.buffers, &plan))
        return false;
    *out = op;
    return true;
}

static bool normalize(lie_deepseek41_attention_operator *out, uint32_t rows,
    const lie_gguf_tensor_info *tensor, lie_deepseek41_device_span weight,
    lie_deepseek41_device_span input, lie_deepseek41_device_span output) {
    const lie_deepseek41_attention_operator op = {
        .norm = true, .request.rms = {(uint32_t)tensor->dimensions[0], rows, true, true},
        .buffers = {input, weight, output}
    };
    lie_deepseek41_rms_plan plan;
    if (!lie_deepseek41_rms_bind(&op.request.rms, &op.buffers, &plan))
        return false;
    *out = op;
    return true;
}

bool lie_deepseek41_attention_project_bind_live(const lie_deepseek41_gguf_catalog *catalog,
    const lie_deepseek41_attention_layer_request *r, const lie_deepseek41_attention_project_buffers *b,
    const lie_deepseek41_device_span *live, size_t live_count,
    lie_deepseek41_attention_project_binding *out) {
    lie_deepseek41_attention_weight_view view;
    lie_deepseek41_attention_layer_plan layer;
    enum { extra_spans = 9 };
    if (!b || !out || live_count > extra_spans || (live_count && !live) ||
        !weight_view(catalog, r, &view, &layer))
        return false;
    lie_deepseek41_attention_project_binding p = {.layer = b->layer};
    const lie_deepseek41_device_span *weights = b->weight;
    p.layer.sinks = weights[LIE_DEEPSEEK41_ATTN_SINKS];
    p.layer.publish.latent_norm = weights[LIE_DEEPSEEK41_ATTN_COMPRESSOR_NORM];
    p.layer.publish.index_projection = weights[LIE_DEEPSEEK41_ATTN_INDEX_KEY];
    p.layer.publish.index_norm = weights[LIE_DEEPSEEK41_ATTN_INDEX_NORM];

#define MAT(out_op, id, groups, input, output, round) \
    matrix((out_op), r->rows, (groups), view.tensor[id], weights[id], (input), (output), (round))
#define NORM(out_op, id, input, output) \
    normalize((out_op), r->rows, view.tensor[id], weights[id], (input), (output))
    lie_deepseek41_attention_operator *ops = p.before;
    /* Q-B stores a BF16-rounded value for the subsequent RoPE stage. */
    if (!NORM(ops++, LIE_DEEPSEEK41_ATTN_NORM, b->hidden, b->normalized) ||
        !MAT(ops++, LIE_DEEPSEEK41_ATTN_QUERY_A, 1, b->normalized, b->query_rank, true) ||
        !MAT(ops++, LIE_DEEPSEEK41_ATTN_KV, 1, b->normalized, p.layer.raw.projected, true) ||
        !NORM(ops++, LIE_DEEPSEEK41_ATTN_QUERY_NORM, b->query_rank, b->query_rank) ||
        !NORM(ops++, LIE_DEEPSEEK41_ATTN_KV_NORM, p.layer.raw.projected, p.layer.raw.projected) ||
        !MAT(ops++, LIE_DEEPSEEK41_ATTN_QUERY_B, 1, b->query_rank, p.layer.query, true))
        return false;
    if (layer.publish.rows &&
        (!MAT(ops++, LIE_DEEPSEEK41_ATTN_COMPRESSOR_KV, 1, b->normalized, p.layer.publish.projected_kv, false) ||
         (layer.layer.ratio == 2u && !MAT(ops++, LIE_DEEPSEEK41_ATTN_COMPRESSOR_GATE, 1,
                                         b->normalized, p.layer.publish.projected_scores, false))))
        return false;
    if (layer.refresh_selection &&
        (!MAT(ops++, LIE_DEEPSEEK41_ATTN_INDEX_QUERY, 1, b->query_rank, p.layer.index_queries, true) ||
         !MAT(ops++, LIE_DEEPSEEK41_ATTN_INDEX_WEIGHT, 1, b->normalized, p.layer.index_weights, true)))
        return false;
    p.before_count = (uint32_t)(ops - p.before);
    if (!MAT(&p.after[0], LIE_DEEPSEEK41_ATTN_OUTPUT_A, catalog->config.output_groups,
             p.layer.output, b->low, true) ||
        !MAT(&p.after[1], LIE_DEEPSEEK41_ATTN_OUTPUT_B, 1, b->low, b->output, true))
        return false;
#undef NORM
#undef MAT

    lie_deepseek41_attention_layer_binding inner;
    if (!lie_deepseek41_attention_layer_bind(&catalog->config, r, &p.layer, &inner))
        return false;

    /* Each sub-operation validates its used lengths. At the whole-layer
     * boundary the caller owns distinct backing spans for those roles. */
    const lie_deepseek41_device_span activations[] = {
        b->hidden, b->normalized, b->query_rank, b->low, b->output, p.layer.query,
        p.layer.output, p.layer.sorted, p.layer.raw.projected, p.layer.raw.ring, p.layer.raw.prefill,
        p.layer.publish.compressed_cache, p.layer.publish.index_cache, p.layer.publish.projected_kv,
        p.layer.publish.projected_scores, p.layer.publish.previous_kv, p.layer.publish.previous_scores,
        p.layer.publish.latent, p.layer.publish.index_keys, p.layer.select.selected,
        p.layer.select.scores, p.layer.select.block_mask, p.layer.select.block_scores, p.layer.select.scratch,
        p.layer.index_queries, p.layer.index_weights
    };
    enum { activation_count = sizeof(activations) / sizeof(*activations) };
    enum { stage_spans = activation_count + LIE_DEEPSEEK41_ATTN_WEIGHT_COUNT };
    lie_deepseek41_device_span spans[stage_spans + extra_spans];
    size_t bytes[stage_spans + extra_spans];
    for (size_t i = 0; i < activation_count; ++i) {
        spans[i] = activations[i];
        bytes[i] = activations[i].data ? activations[i].bytes : 0u;
    }
    for (size_t i = 0; i < LIE_DEEPSEEK41_ATTN_WEIGHT_COUNT; ++i) {
        spans[activation_count + i] = weights[i];
        if (view.tensor[i] && view.tensor[i]->data_bytes > SIZE_MAX)
            return false;
        bytes[activation_count + i] = view.tensor[i] ? (size_t)view.tensor[i]->data_bytes : 0u;
    }
    for (size_t i = 0; i < live_count; ++i) {
        spans[stage_spans + i] = live[i];
        bytes[stage_spans + i] = live[i].bytes;
    }
    if (!lie_deepseek41_spans_valid(spans, bytes, NULL, stage_spans + live_count))
        return false;
    *out = p;
    return true;
}

bool lie_deepseek41_attention_project_bind(const lie_deepseek41_gguf_catalog *catalog,
    const lie_deepseek41_attention_layer_request *r, const lie_deepseek41_attention_project_buffers *b,
    lie_deepseek41_attention_project_binding *out) {
    return lie_deepseek41_attention_project_bind_live(catalog, r, b, NULL, 0, out);
}
