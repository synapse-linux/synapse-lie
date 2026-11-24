/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_session_layout.h"
#include "deepseek41_device_internal.h"

static bool arenas_valid(const lie_deepseek41_session_layout *p, const lie_deepseek41_session_arenas *a) {
    if (!p || !p->kv_bytes || !p->scratch_bytes || !a || !a->fixed.plan)
        return false;
    const lie_deepseek41_resident_sizes fixed = lie_deepseek41_resident_plan_sizes(a->fixed.plan);
    const lie_deepseek41_device_span spans[] = {a->kv, a->scratch, a->fixed.arena};
    const size_t sizes[] = {p->kv_bytes, p->scratch_bytes, fixed.arena_bytes};
    const size_t align[] = {
        LIE_DEEPSEEK41_SESSION_ALIGNMENT, LIE_DEEPSEEK41_SESSION_ALIGNMENT, LIE_DEEPSEEK41_RESIDENT_ALIGNMENT
    };
    return fixed.arena_bytes && lie_deepseek41_spans_valid(spans, sizes, align, 3u);
}

static lie_deepseek41_device_span slice(lie_deepseek41_device_span a, lie_deepseek41_session_range r) {
    if (!r.bytes || r.offset > a.bytes || r.bytes > a.bytes - r.offset ||
        (uintptr_t)a.data > UINTPTR_MAX - r.offset - r.bytes)
        return (lie_deepseek41_device_span){0};
    return (lie_deepseek41_device_span){(void *)((uintptr_t)a.data + r.offset), r.bytes};
}

static bool hc_weight_bind(const lie_deepseek41_resident_binding *b, const lie_deepseek41_tensor *fn,
    const lie_deepseek41_tensor *scale, const lie_deepseek41_tensor *base, lie_deepseek41_hc_weights *out) {
    return lie_deepseek41_resident_view(b, fn, &out->projection) &&
           lie_deepseek41_resident_view(b, scale, &out->scales) &&
           lie_deepseek41_resident_view(b, base, &out->bias);
}

static bool bind_attention(const lie_deepseek41_gguf_catalog *c, const lie_deepseek41_session_layout *p,
    const lie_deepseek41_session_arenas *a, const lie_deepseek41_attention_layer_request *r,
    lie_deepseek41_hc_attention_buffers *out) {
    lie_deepseek41_attention_weight_view weights;
    lie_deepseek41_kv_layer kv;
    if (!lie_deepseek41_attention_weights_view(c, r, &weights) ||
        !lie_deepseek41_kv_layer_make(&c->config, r->layer, r->context, &kv))
        return false;
    const lie_deepseek41_layer_tensors *t = &c->layers[r->layer];
#define S(field) slice(a->scratch, p->field)
    lie_deepseek41_hc_attention_buffers b = {
        .hc = {
            .residual = S(common.residual), .prior = S(common.ffn_split), .flat_norm = S(common.flat_norm),
            .mix = S(common.mix), .split = S(common.attention_split), .collapsed = S(common.collapsed)
        },
        .output_residual = S(common.after_attention),
        .attention = {
            .normalized = S(common.normalized), .query_rank = S(attention.query_rank),
            .low = S(attention.low), .output = S(attention.block),
            .layer = {
                .raw = {S(attention.raw), slice(a->kv, p->ring[r->layer]), S(attention.prefill)},
                .publish = {
                    .projected_kv = S(attention.compressor_kv), .projected_scores = S(attention.compressor_score),
                    .latent = S(attention.latent), .index_keys = S(attention.index_keys)
                },
                .select = {
                    .scores = S(attention.scores), .selected = S(common.selected), .block_scores = S(attention.block_scores),
                    .block_mask = S(common.block_mask), .scratch = S(attention.index_scratch)
                },
                .query = S(attention.query), .index_queries = S(attention.index_queries),
                .index_weights = S(attention.index_weights), .output = S(attention.output), .sorted = S(attention.sorted)
            }
        }
    };
    if (kv.owner != UINT32_MAX) {
        lie_deepseek41_kv_publish_buffers *publish = &b.attention.layer.publish;
        publish->compressed_cache = slice(a->kv, p->kv[kv.owner].latent);
        publish->index_cache = slice(a->kv, p->kv[kv.owner].index);
        publish->previous_kv = slice(a->kv, p->kv[kv.owner].previous);
        publish->previous_scores = slice(a->kv, p->kv[kv.owner].previous_scores);
    }
    for (size_t i = 0; i < LIE_DEEPSEEK41_ATTN_WEIGHT_COUNT; ++i) {
        const lie_deepseek41_tensor tensor = {weights.index[i], weights.tensor[i]};
        if (tensor.info && !lie_deepseek41_resident_view(&a->fixed, &tensor, &b.attention.weight[i]))
            return false;
    }
    lie_deepseek41_hc_attention_binding verified;
    if (!hc_weight_bind(&a->fixed, &t->hc_attn_fn, &t->hc_attn_scale, &t->hc_attn_base, &b.hc.weights) ||
        !lie_deepseek41_hc_attention_bind(c, r, &b, &verified))
        return false;
    *out = b;
    return true;
}

static bool bind_ffn(const lie_deepseek41_gguf_catalog *c, const lie_deepseek41_session_layout *p,
    const lie_deepseek41_session_arenas *a, const lie_deepseek41_router_request *r, lie_deepseek41_ffn_buffers *out) {
    const lie_deepseek41_layer_tensors *t = &c->layers[r->layer];
    const uint32_t total = r->rows * LIE_DEEPSEEK41_EXPERTS_PER_TOKEN;
    const uint32_t capacity = p->routed_capacity < total ? p->routed_capacity : total;
    lie_deepseek41_ffn_buffers b = {
        .hc = {
            .residual = S(common.after_attention), .prior = S(common.attention_split), .flat_norm = S(common.flat_norm),
            .mix = S(common.mix), .split = S(common.ffn_split), .collapsed = S(common.collapsed)
        },
        .router = {
            .normalized = S(common.normalized), .logits = S(ffn.logits),
            .selected = S(ffn.selected), .weights = S(ffn.weights)
        },
        .shared_gate_result = S(ffn.gate), .shared_up_result = S(ffn.up), .shared_middle = S(ffn.middle),
        .shared_output = S(ffn.shared), .routed_capacity = capacity,
        .routed = {
            .slots = S(ffn.slots), .input_q8 = S(ffn.input_q8), .middle = S(ffn.routed_middle),
            .output = S(ffn.routed_output), .lane_carry = S(ffn.lane_carry)
        },
        .output_residual = S(common.residual)
    };
    const lie_deepseek41_tensor *bias = r->visual_bias ? &t->ffn_exp_probs_vl : &t->ffn_exp_probs_b;
    const lie_deepseek41_resident_binding *fixed = &a->fixed;
    lie_deepseek41_ffn_binding verified;
    if (!hc_weight_bind(fixed, &t->hc_ffn_fn, &t->hc_ffn_scale, &t->hc_ffn_base, &b.hc.weights) ||
        !lie_deepseek41_resident_view(fixed, &t->ffn_norm, &b.router.norm_weight) ||
        !lie_deepseek41_resident_view(fixed, &t->ffn_gate_inp, &b.router.gate) ||
        !lie_deepseek41_resident_view(fixed, bias, &b.router.bias) ||
        !lie_deepseek41_resident_view(fixed, &t->ffn_gate_shexp, &b.shared_gate) ||
        !lie_deepseek41_resident_view(fixed, &t->ffn_up_shexp, &b.shared_up) ||
        !lie_deepseek41_resident_view(fixed, &t->ffn_down_shexp, &b.shared_down) ||
        !lie_deepseek41_ffn_bind(c, r, &b, &verified))
        return false;
    *out = b;
    return true;
}

static bool bind_engram(const lie_deepseek41_session_layout *p, const lie_deepseek41_session_arenas *a,
    const lie_deepseek41_layer_tensors *t, uint32_t rows, lie_deepseek41_engram_buffers *out) {
    lie_deepseek41_engram_buffers b = {.field = {
        [LIE_ENGRAM_EMBEDDINGS] = S(engram.rows), [LIE_ENGRAM_RESIDUAL] = S(common.residual),
        [LIE_ENGRAM_PROJECTED] = S(engram.projected), [LIE_ENGRAM_HALF_INPUT] = S(engram.half_input)
    }};
    lie_deepseek41_engram_stage_plan verified;
    if (!lie_deepseek41_resident_view(&a->fixed, &t->engram_kv, &b.field[LIE_ENGRAM_PROJECTION]) ||
        !lie_deepseek41_resident_view(&a->fixed, &t->engram_q_norm, &b.field[LIE_ENGRAM_Q_NORM]) ||
        !lie_deepseek41_resident_view(&a->fixed, &t->engram_k_norm, &b.field[LIE_ENGRAM_K_NORM]) ||
        !lie_deepseek41_engram_stage_bind(rows, &b, &verified))
        return false;
    *out = b;
    return true;
}

bool lie_deepseek41_session_layer_bind(const lie_deepseek41_gguf_catalog *c,
    const lie_deepseek41_session_layout *p, const lie_deepseek41_session_arenas *a,
    const lie_deepseek41_attention_layer_request *r, bool visual, lie_deepseek41_session_layer_buffers *out) {
    if (!c || !r || !out || !arenas_valid(p, a) || r->layer >= LIE_DEEPSEEK41_LAYERS ||
        r->context != p->context || !r->rows || r->rows > p->max_rows)
        return false;
    lie_deepseek41_session_layer_buffers b = {0};
    const lie_deepseek41_router_request router = {r->layer, r->rows, visual};
    const lie_deepseek41_layer_tensors *t = &c->layers[r->layer];
    b.add_engram = !visual && t->engram_kv.info;
    if (!bind_attention(c, p, a, r, &b.attention) ||
        !bind_ffn(c, p, a, &router, &b.ffn) ||
        (b.add_engram && !bind_engram(p, a, t, r->rows, &b.engram)))
        return false;
    *out = b;
    return true;
}

bool lie_deepseek41_session_embed_bind(const lie_deepseek41_gguf_catalog *c,
    const lie_deepseek41_session_layout *p, const lie_deepseek41_session_arenas *a, uint32_t rows,
    lie_deepseek41_embed_buffers *out) {
    if (!c || !out || !arenas_valid(p, a) || rows > p->max_rows)
        return false;
    lie_deepseek41_embed_buffers b = {.tokens = S(common.tokens), .residual = S(common.residual)};
    const lie_deepseek41_embed_request request = {.rows = rows};
    lie_gpu_launch_grid verified;
    if (!lie_deepseek41_resident_view(&a->fixed, &c->token_embedding, &b.embedding) ||
        !lie_deepseek41_embed_bind(c, &request, &b, &verified))
        return false;
    *out = b;
    return true;
}

bool lie_deepseek41_session_readout_bind(const lie_deepseek41_gguf_catalog *c,
    const lie_deepseek41_session_layout *p, const lie_deepseek41_session_arenas *a,
    uint32_t first, uint32_t rows, lie_deepseek41_readout_buffers *out) {
    if (!c || !out || !arenas_valid(p, a) || first >= p->max_rows || rows > p->max_rows - first ||
        rows > p->max_readout_rows)
        return false;
    const size_t residual = LIE_DEEPSEEK41_HIDDEN * LIE_DEEPSEEK41_HC_CHANNELS * sizeof(float);
    const size_t split = LIE_DEEPSEEK41_HC_SPLIT_WIDTH * sizeof(float);
    const lie_deepseek41_session_range input = {p->common.residual.offset + first * residual, rows * residual};
    const lie_deepseek41_session_range prior = {p->common.ffn_split.offset + first * split, rows * split};
    lie_deepseek41_readout_buffers b = {
        .hc = {slice(a->scratch, input), slice(a->scratch, prior), S(common.collapsed)},
        .normalized = S(common.normalized), .logits = S(logits)
    };
    const lie_deepseek41_readout_request request = {rows, LIE_DEEPSEEK41_HC_SPLIT};
    lie_deepseek41_readout_plan verified;
    if (!lie_deepseek41_resident_view(&a->fixed, &c->output_norm, &b.norm) ||
        !lie_deepseek41_resident_view(&a->fixed, &c->output, &b.head) ||
        !lie_deepseek41_readout_bind(c, &request, &b, &verified))
        return false;
    *out = b;
    return true;
}
#undef S
