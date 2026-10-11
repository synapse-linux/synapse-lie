/* SPDX-License-Identifier: MIT */
#include "lie/qwen4exp_gguf.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct lie_qwen4exp_gguf {
    const lie_gguf_file *file;
    lie_qwen4exp_config config;
    lie_qwen4exp_global global;
    lie_qwen4exp_layer layer[LIE_QWEN4EXP_Q2_LAYERS];
};

static lie_status fail(lie_error *e, lie_status s, const char *message) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", message);
    return s;
}

static lie_status metadata_u32(const lie_gguf_file *f, const char *key,
                               uint32_t *out, lie_error *e) {
    uint64_t value;
    lie_status s = lie_gguf_metadata_u64(f, key, &value, e);
    if (s != LIE_OK) return s;
    if (value > UINT32_MAX) return fail(e, LIE_RESOURCE_LIMIT, "Qwen4Exp metadata exceeds uint32");
    *out = (uint32_t)value;
    return LIE_OK;
}

static lie_status metadata_array_u32(const lie_gguf_file *f, const char *key,
                                     uint32_t *dst, size_t capacity,
                                     size_t expected, lie_error *e) {
    size_t count = 0;
    lie_status s = lie_gguf_metadata_array_u32(f, key, dst, capacity, &count, e);
    if (s != LIE_OK) return s;
    if (count != expected) return fail(e, LIE_INVALID, "Qwen4Exp metadata array length differs from model geometry");
    return LIE_OK;
}

static lie_status metadata_array_u64(const lie_gguf_file *f, const char *key,
                                     uint64_t *dst, size_t capacity,
                                     size_t expected, lie_error *e) {
    size_t count = 0;
    lie_status s = lie_gguf_metadata_array_u64(f, key, dst, capacity, &count, e);
    if (s != LIE_OK) return s;
    if (count != expected) return fail(e, LIE_INVALID, "Qwen4Exp PLE metadata array length differs from model geometry");
    return LIE_OK;
}

static lie_status bind_tensor(const lie_gguf_file *f, const char *name,
                              int required, lie_qwen4exp_tensor *out,
                              lie_error *e) {
    size_t index = lie_gguf_tensor_find(f, name);
    if (index == SIZE_MAX) {
        *out = (lie_qwen4exp_tensor){.index = SIZE_MAX};
        return required ? fail(e, LIE_INVALID, "Required Qwen4Exp tensor is missing") : LIE_OK;
    }
    const lie_gguf_tensor_info *info = lie_gguf_tensor_at(f, index);
    if (!info) return fail(e, LIE_BACKEND_FAILED, "GGUF tensor index became unavailable");
    *out = (lie_qwen4exp_tensor){.index = index, .info = info};
    return LIE_OK;
}

static lie_status named_tensor(const lie_gguf_file *f, uint32_t layer,
                               const char *stem, const char *suffix,
                               int required, lie_qwen4exp_tensor *out,
                               lie_error *e) {
    char name[96];
    int n = snprintf(name, sizeof(name), "blk.%u.%s%s", layer, stem, suffix);
    if (n < 0 || (size_t)n >= sizeof(name))
        return fail(e, LIE_RESOURCE_LIMIT, "Qwen4Exp tensor name exceeds its bound");
    return bind_tensor(f, name, required, out, e);
}

static lie_status global_tensor(const lie_gguf_file *f, const char *name,
                                int required, lie_qwen4exp_tensor *out,
                                lie_error *e) {
    return bind_tensor(f, name, required, out, e);
}

static int shape_is(const lie_qwen4exp_tensor *t, uint32_t rank,
                    const uint64_t *dims) {
    if (!t || !t->info || t->info->rank != rank) return 0;
    for (uint32_t i = 0; i < rank; ++i)
        if (t->info->dimensions[i] != dims[i]) return 0;
    return 1;
}

static int shape_or_fail(const lie_qwen4exp_tensor *t, uint32_t rank,
                         const uint64_t *dims, lie_error *e,
                         const char *message) {
    return shape_is(t, rank, dims) ? 1 :
           (fail(e, LIE_INVALID, message), 0);
}

/* TensorFold stores grouped HC norm scales as a flat [hidden * streams]
 * vector. GGUF also permits the equivalent [hidden, streams] view used by
 * earlier fixtures; both layouts have the same contiguous element order. */
static int hc_norm_shape(const lie_qwen4exp_tensor *t,
                         const lie_qwen4exp_config *c) {
    if (!t || !t->info || !c || !c->hidden || !c->hc_streams) return 0;
    const uint64_t wide = (uint64_t)c->hidden * c->hc_streams;
    if (t->info->rank == 1)
        return t->info->dimensions[0] == wide;
    const uint64_t dims[2] = {c->hidden, c->hc_streams};
    return shape_is(t, 2, dims);
}

static int hc_norm_shape_or_fail(const lie_qwen4exp_tensor *t,
                                 const lie_qwen4exp_config *c,
                                 lie_error *e, const char *message) {
    return hc_norm_shape(t, c) ? 1 : (fail(e, LIE_INVALID, message), 0);
}

/* Dense operands retain the GGUF representation used by the checkpoint.
 * Q8_0 is the quantized dense-matrix format in the Antirez Q2 model; the
 * other accepted types cover unquantized control/vector tensors and the
 * explicitly F16 HC inject tensors. The Q2 expert formats are intentionally
 * absent here and are admitted only by bind_moe(). */
static int dense_type_supported(const lie_qwen4exp_tensor *t) {
    if (!t || !t->info) return 0;
    switch (t->info->type) {
        case LIE_GGUF_F32:
        case LIE_GGUF_F16:
        case LIE_GGUF_BF16:
        case LIE_GGUF_Q8_0:
            return 1;
        default:
            return 0;
    }
}

static lie_status dense_tensors_supported(const lie_qwen4exp_tensor *const *tensors,
                                           size_t count, lie_error *e) {
    for (size_t i = 0; i < count; ++i)
        if (!dense_type_supported(tensors[i]))
            return fail(e, LIE_UNSUPPORTED,
                        "Qwen4Exp dense tensor format is not supported by the Q2 profile");
    return LIE_OK;
}

static lie_status parse_config(const lie_gguf_file *f,
                               lie_qwen4exp_config *c, lie_error *e) {
    const char *architecture = NULL;
    size_t architecture_bytes = 0;
    lie_status s = lie_gguf_metadata_string(f, "general.architecture",
                                            &architecture, &architecture_bytes, e);
    if (s != LIE_OK) return s;
    if (architecture_bytes != sizeof("qwen4exp") - 1 ||
        memcmp(architecture, "qwen4exp", sizeof("qwen4exp") - 1) != 0)
        return fail(e, LIE_UNSUPPORTED, "GGUF architecture is not qwen4exp");

    struct { const char *key; uint32_t *value; } fields[] = {
        {"qwen4exp.block_count", &c->stored_layers},
        {"qwen4exp.nextn_predict_layers", &c->predictor_layers},
        {"qwen4exp.context_length", &c->context_length},
        {"qwen4exp.embedding_length", &c->hidden},
        {"qwen4exp.vocab_size", &c->vocabulary},
        {"qwen4exp.expert_count", &c->experts},
        {"qwen4exp.expert_used_count", &c->experts_used},
        {"qwen4exp.expert_feed_forward_length", &c->expert_width},
        {"qwen4exp.expert_shared_feed_forward_length", &c->shared_expert_width},
        {"ds4.qwen4.down.logical_input", &c->down_logical_width},
        {"ds4.qwen4.down.physical_input", &c->down_physical_width},
        {"qwen4exp.hyper_connection.count", &c->hc_streams},
        {"qwen4exp.hyper_connection.low_rank", &c->hc_low_rank},
        {"qwen4exp.attention.head_count", &c->attention_heads},
        {"qwen4exp.attention.head_count_kv", &c->attention_kv_heads},
        {"qwen4exp.attention.key_length", &c->attention_key_length},
        {"qwen4exp.attention.value_length", &c->attention_value_length},
        {"qwen4exp.rope.dimension_count", &c->rope_dimension},
        {"qwen4exp.ssm.conv_kernel", &c->ssm_conv_kernel},
        {"qwen4exp.ssm.state_size", &c->ssm_state_size},
        {"qwen4exp.ssm.group_count", &c->ssm_group_count},
        {"qwen4exp.ssm.time_step_rank", &c->ssm_time_step_rank},
        {"qwen4exp.ssm.inner_size", &c->ssm_inner_size},
        {"qwen4exp.attention.indexer.head_count", &c->qsa_heads},
        {"qwen4exp.attention.indexer.key_length", &c->qsa_key_length},
        {"qwen4exp.attention.indexer.top_k", &c->qsa_top_k},
        {"qwen4exp.embedding_length_per_layer_input", &c->ple_dimension},
        {"qwen4exp.ple.ngram_size", &c->ple_ngram_size},
        {"qwen4exp.ple.heads_per_ngram", &c->ple_heads_per_ngram},
        {"qwen4exp.ple.conv_kernel", &c->ple_kernel},
        {"qwen4exp.ple.eos_token_id", &c->ple_eos}
    };
    for (size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); ++i) {
        s = metadata_u32(f, fields[i].key, fields[i].value, e);
        if (s != LIE_OK) return s;
    }
    s = lie_gguf_metadata_f64(f, "qwen4exp.attention.layer_norm_rms_epsilon",
                               &c->rms_epsilon, e);
    if (s != LIE_OK) return s;
    s = lie_gguf_metadata_f64(f, "qwen4exp.rope.freq_base", &c->rope_freq_base, e);
    if (s != LIE_OK) return s;
    uint32_t full_attention_interval;
    s = metadata_u32(f, "qwen4exp.full_attention_interval",
                     &full_attention_interval, e);
    if (s != LIE_OK) return s;
    if (full_attention_interval != 4)
        return fail(e, LIE_UNSUPPORTED, "GGUF full-attention interval differs from the Antirez Q2 profile");
    if (c->stored_layers <= c->predictor_layers)
        return fail(e, LIE_INVALID, "Qwen4Exp has no autoregressive trunk layers");
    c->trunk_layers = c->stored_layers - c->predictor_layers;
    if (c->trunk_layers != LIE_QWEN4EXP_Q2_LAYERS || c->hidden != 2560 ||
        c->context_length != 262144 ||
        c->experts != 512 || c->experts_used != 10 || c->expert_width != 640 ||
        c->shared_expert_width != 640 || c->down_logical_width != c->expert_width ||
        c->down_physical_width != 768 || c->hc_streams != 4 ||
        c->predictor_layers != 1 || c->ple_dimension != 160 ||
        c->hc_low_rank != 320 ||
        c->attention_heads != 24 || c->attention_kv_heads != 2 ||
        c->attention_key_length != 256 || c->attention_value_length != 256 ||
        c->rope_dimension != 64 || c->ssm_conv_kernel != 4 ||
        c->ssm_state_size != 128 || c->ssm_group_count != 16 ||
        c->ssm_time_step_rank != 48 || c->ssm_inner_size != 6144 ||
        c->qsa_heads != 4 || c->qsa_key_length != 128 || c->qsa_top_k != 2048 ||
        c->ple_ngram_size != 3 || c->ple_heads_per_ngram != 8 ||
        c->ple_kernel != 4 || c->ple_eos != 248044)
        return fail(e, LIE_UNSUPPORTED, "GGUF metadata does not match the Antirez Q2 model profile");
    if (!(c->rms_epsilon >= 0.999999e-6 && c->rms_epsilon <= 1.000001e-6) ||
        !(c->rope_freq_base >= 9999999.999 && c->rope_freq_base <= 10000000.001))
        return fail(e, LIE_UNSUPPORTED, "Qwen4Exp RMS or RoPE metadata differs from the Antirez Q2 profile");

    uint32_t compress[LIE_QWEN4EXP_Q2_LAYERS + 1];
    s = metadata_array_u32(f, "qwen4exp.attention.compress_ratios", compress,
                           sizeof(compress) / sizeof(compress[0]), c->stored_layers, e);
    if (s != LIE_OK) return s;
    for (uint32_t i = 0; i < c->trunk_layers; ++i) {
        if (compress[i] != 0 && compress[i] != full_attention_interval)
            return fail(e, LIE_UNSUPPORTED, "Qwen4Exp attention schedule differs from the Antirez Q2 profile");
        if (compress[i]) ++c->full_attention_layers;
        else ++c->recurrent_layers;
    }
    if (c->full_attention_layers != 12 || c->recurrent_layers != 36 ||
        compress[c->trunk_layers] != 4)
        return fail(e, LIE_UNSUPPORTED, "Qwen4Exp attention schedule differs from the Antirez Q2 profile");

    uint32_t ple_layers[1];
    s = metadata_array_u32(f, "qwen4exp.ple.layers", ple_layers, 1, 1, e);
    if (s != LIE_OK) return s;
    if (ple_layers[0] >= c->trunk_layers || compress[ple_layers[0]] ||
        c->ple_ngram_size < 2 || c->ple_ngram_size > LIE_QWEN4EXP_PLE_NGRAM_LIMIT ||
        !c->ple_heads_per_ngram || !c->ple_kernel)
        return fail(e, LIE_INVALID, "Qwen4Exp PLE layer or geometry is invalid");
    c->ple_layer = ple_layers[0];
    if (c->ple_heads_per_ngram > UINT32_MAX / (c->ple_ngram_size - 1))
        return fail(e, LIE_RESOURCE_LIMIT, "Qwen4Exp PLE head count overflows");
    c->ple_heads = (c->ple_ngram_size - 1) * c->ple_heads_per_ngram;
    if (!c->ple_heads || c->ple_heads > LIE_QWEN4EXP_PLE_HEAD_LIMIT)
        return fail(e, LIE_RESOURCE_LIMIT, "Qwen4Exp PLE head count exceeds the profile limit");

    s = metadata_array_u64(f, "qwen4exp.ple.layer_multipliers",
                           c->ple_layer_multipliers,
                           LIE_QWEN4EXP_PLE_NGRAM_LIMIT,
                           c->ple_ngram_size, e);
    if (s != LIE_OK) return s;
    s = metadata_array_u64(f, "qwen4exp.ple.head_offsets", c->ple_head_offsets,
                           LIE_QWEN4EXP_PLE_HEAD_LIMIT, c->ple_heads, e);
    if (s != LIE_OK) return s;
    s = metadata_array_u64(f, "qwen4exp.ple.head_vocab_sizes",
                           c->ple_head_vocab_sizes, LIE_QWEN4EXP_PLE_HEAD_LIMIT,
                           c->ple_heads, e);
    if (s != LIE_OK) return s;
    for (uint32_t h = 0; h < c->ple_heads; ++h) {
        uint64_t end;
        if (!c->ple_head_vocab_sizes[h] ||
            c->ple_head_offsets[h] > UINT32_MAX ||
            c->ple_head_vocab_sizes[h] > UINT32_MAX ||
            c->ple_head_vocab_sizes[h] > UINT32_MAX - c->ple_head_offsets[h])
            return fail(e, LIE_INVALID, "Qwen4Exp PLE head row range is invalid");
        end = c->ple_head_offsets[h] + c->ple_head_vocab_sizes[h];
        if (end > UINT64_C(320001536))
            return fail(e, LIE_INVALID, "Qwen4Exp PLE head range exceeds the Antirez Q2 table");
    }
    s = lie_gguf_metadata_u64(f, "qwen4exp.ple.row_count", &c->ple_rows, e);
    if (s != LIE_OK) return s;
    uint32_t ple_row_dimension;
    s = metadata_u32(f, "qwen4exp.ple.row_dimension", &ple_row_dimension, e);
    if (s != LIE_OK) return s;
    if (c->ple_rows != UINT64_C(320001536) || ple_row_dimension != c->ple_dimension)
        return fail(e, LIE_UNSUPPORTED, "GGUF PLE row geometry differs from the Antirez Q2 profile");
    return LIE_OK;
}

static lie_status bind_global(const lie_gguf_file *f, lie_qwen4exp_gguf *m,
                              lie_error *e) {
    lie_qwen4exp_global *g = &m->global;
    lie_status s = global_tensor(f, "token_embd.weight", 1, &g->embedding, e);
    if (s != LIE_OK) return s;
    s = global_tensor(f, "output.weight", 0, &g->output, e);
    if (s != LIE_OK) return s;
    g->output_tied = g->output.index == SIZE_MAX;
    if (g->output_tied) g->output = g->embedding;
    s = global_tensor(f, "output_hc_norm.weight", 1, &g->hc_head_norm, e);
    if (s != LIE_OK) return s;
    s = global_tensor(f, "output_hc_down.weight", 1, &g->hc_head_down, e);
    if (s != LIE_OK) return s;
    s = global_tensor(f, "output_hc_up.weight", 1, &g->hc_head_up, e);
    if (s != LIE_OK) return s;
    s = global_tensor(f, "per_layer_token_embd.weight", 1, &g->ple_table, e);
    if (s != LIE_OK) return s;
    const uint64_t embedding_dims[2] = {m->config.hidden, m->config.vocabulary};
    const uint64_t ple_dims[2] = {m->config.ple_dimension, m->config.ple_rows};
    const uint64_t hc_down_dims[2] = {
        (uint64_t)m->config.hidden * m->config.hc_streams, m->config.hc_low_rank
    };
    const uint64_t hc_up_dims[2] = {
        m->config.hc_low_rank, (uint64_t)m->config.hidden * m->config.hc_streams
    };
    if (!shape_or_fail(&g->embedding, 2, embedding_dims, e,
                       "Qwen4Exp embedding dimensions differ from metadata") ||
        !shape_or_fail(&g->output, 2, embedding_dims, e,
                       "Qwen4Exp output dimensions differ from metadata") ||
        !hc_norm_shape_or_fail(&g->hc_head_norm, &m->config, e,
                       "Qwen4Exp final HC norm dimensions differ") ||
        !shape_or_fail(&g->hc_head_down, 2, hc_down_dims, e,
                       "Qwen4Exp final HC down dimensions differ") ||
        !shape_or_fail(&g->hc_head_up, 2, hc_up_dims, e,
                       "Qwen4Exp final HC up dimensions differ") ||
        !shape_or_fail(&g->ple_table, 2, ple_dims, e,
                       "Qwen4Exp PLE table dimensions differ from metadata"))
        return LIE_INVALID;
    const lie_qwen4exp_tensor *dense[] = {
        &g->embedding, &g->output, &g->hc_head_norm,
        &g->hc_head_down, &g->hc_head_up
    };
    s = dense_tensors_supported(dense, sizeof(dense) / sizeof(dense[0]), e);
    if (s != LIE_OK) return s;
    if (g->ple_table.info->type != LIE_GGUF_BF16)
        return fail(e, LIE_INVALID, "Qwen4Exp global tensor dimensions or PLE encoding differ");
    return LIE_OK;
}

static lie_status bind_hc(const lie_gguf_file *f, uint32_t i,
                          const lie_qwen4exp_config *c,
                          lie_qwen4exp_layer *l, lie_error *e) {
    lie_qwen4exp_tensor *refs[] = {
        &l->attn_norm, &l->attn_down, &l->attn_up, &l->attn_inject,
        &l->ffn_norm, &l->ffn_down, &l->ffn_up, &l->ffn_inject
    };
    static const char *const names[] = {
        "hc_attn_norm.weight", "hc_attn_down.weight", "hc_attn_up.weight", "hc_attn_inject.weight",
        "hc_ffn_norm.weight", "hc_ffn_down.weight", "hc_ffn_up.weight", "hc_ffn_inject.weight"
    };
    for (size_t j = 0; j < sizeof(refs) / sizeof(refs[0]); ++j) {
        lie_status s = named_tensor(f, i, names[j], "", 1, refs[j], e);
        if (s != LIE_OK) return s;
    }
    const lie_qwen4exp_tensor *dense[] = {
        &l->attn_norm, &l->attn_down, &l->attn_up, &l->attn_inject,
        &l->ffn_norm, &l->ffn_down, &l->ffn_up, &l->ffn_inject
    };
    lie_status s = dense_tensors_supported(dense, sizeof(dense) / sizeof(dense[0]), e);
    if (s != LIE_OK) return s;
    const uint64_t down_dims[2] = {
        (uint64_t)c->hidden * c->hc_streams, c->hc_low_rank
    };
    const uint64_t up_dims[2] = {
        c->hc_low_rank, (uint64_t)c->hidden * c->hc_streams
    };
    if (!hc_norm_shape_or_fail(&l->attn_norm, c, e,
                       "Qwen4Exp attention HC norm dimensions differ") ||
        !shape_or_fail(&l->attn_down, 2, down_dims, e,
                       "Qwen4Exp attention HC down dimensions differ") ||
        !shape_or_fail(&l->attn_up, 2, up_dims, e,
                       "Qwen4Exp attention HC up dimensions differ") ||
        !hc_norm_shape_or_fail(&l->ffn_norm, c, e,
                       "Qwen4Exp FFN HC norm dimensions differ") ||
        !shape_or_fail(&l->ffn_down, 2, down_dims, e,
                       "Qwen4Exp FFN HC down dimensions differ") ||
        !shape_or_fail(&l->ffn_up, 2, up_dims, e,
                       "Qwen4Exp FFN HC up dimensions differ"))
        return LIE_INVALID;
    const uint64_t inject_dims[2] = {(uint64_t)c->hidden * c->hc_streams,
                                     c->hc_streams};
    if (l->attn_inject.info->type != LIE_GGUF_F16 ||
        l->ffn_inject.info->type != LIE_GGUF_F16 ||
        !shape_is(&l->attn_inject, 2, inject_dims) ||
        !shape_is(&l->ffn_inject, 2, inject_dims))
        return fail(e, LIE_INVALID, "Qwen4Exp hyper-connection inject must retain its F16 source layout");
    return LIE_OK;
}

static lie_status bind_moe(const lie_gguf_file *f, uint32_t i,
                           const lie_qwen4exp_config *c,
                           lie_qwen4exp_layer *l, lie_error *e) {
    lie_qwen4exp_tensor *refs[] = {
        &l->router, &l->gate_experts, &l->up_experts, &l->down_experts
    };
    static const char *const names[] = {
        "ffn_gate_inp.weight", "ffn_gate_exps.weight",
        "ffn_up_exps.weight", "ffn_down_exps.weight"
    };
    for (size_t j = 0; j < sizeof(refs) / sizeof(refs[0]); ++j) {
        lie_status s = named_tensor(f, i, names[j], "", 1, refs[j], e);
        if (s != LIE_OK) return s;
    }
    const uint64_t router_dims[2] = {c->hidden, c->experts};
    const uint64_t gate_up_dims[3] = {c->hidden, c->expert_width, c->experts};
    const uint64_t down_dims[3] = {c->down_physical_width, c->hidden, c->experts};
    if (!shape_or_fail(&l->router, 2, router_dims, e,
                       "Qwen4Exp router dimensions differ") ||
        !shape_or_fail(&l->gate_experts, 3, gate_up_dims, e,
                       "Qwen4Exp gate dimensions differ") ||
        !shape_or_fail(&l->up_experts, 3, gate_up_dims, e,
                       "Qwen4Exp up dimensions differ") ||
        !shape_or_fail(&l->down_experts, 3, down_dims, e,
                       "Qwen4Exp padded down dimensions differ"))
        return LIE_INVALID;
    if (l->gate_experts.info->type != LIE_GGUF_IQ2_XXS ||
        l->up_experts.info->type != LIE_GGUF_IQ2_XXS ||
        l->down_experts.info->type != LIE_GGUF_Q2_K)
        return fail(e, LIE_INVALID, "Qwen4Exp routed expert shapes or source quantization differ from Antirez Q2");
    const lie_qwen4exp_tensor *router[] = {&l->router};
    lie_status s = dense_tensors_supported(router, 1, e);
    if (s != LIE_OK) return s;

    static const char *const shared_names[] = {
        "ffn_gate_inp_shexp.weight", "ffn_gate_shexp.weight",
        "ffn_up_shexp.weight", "ffn_down_shexp.weight"
    };
    lie_qwen4exp_tensor *shared[] = {
        &l->shared_router, &l->shared_gate, &l->shared_up, &l->shared_down
    };
    for (size_t j = 0; j < sizeof(shared) / sizeof(shared[0]); ++j) {
        lie_status s = named_tensor(f, i, shared_names[j], "", 1, shared[j], e);
        if (s != LIE_OK) return s;
    }
    const lie_qwen4exp_tensor *shared_dense[] = {
        &l->shared_router, &l->shared_gate, &l->shared_up, &l->shared_down
    };
    s = dense_tensors_supported(shared_dense,
        sizeof(shared_dense) / sizeof(shared_dense[0]), e);
    if (s != LIE_OK) return s;
    const uint64_t shared_router_dims[1] = {c->hidden};
    const uint64_t shared_gate_up_dims[2] = {c->hidden, c->shared_expert_width};
    const uint64_t shared_down_dims[2] = {c->shared_expert_width, c->hidden};
    if (!shape_or_fail(&l->shared_router, 1, shared_router_dims, e,
                       "Qwen4Exp shared-router dimensions differ") ||
        !shape_or_fail(&l->shared_gate, 2, shared_gate_up_dims, e,
                       "Qwen4Exp shared-gate dimensions differ") ||
        !shape_or_fail(&l->shared_up, 2, shared_gate_up_dims, e,
                       "Qwen4Exp shared-up dimensions differ") ||
        !shape_or_fail(&l->shared_down, 2, shared_down_dims, e,
                       "Qwen4Exp shared-down dimensions differ"))
        return LIE_INVALID;
    return LIE_OK;
}

static lie_status bind_branch(const lie_gguf_file *f, uint32_t i,
                              const lie_qwen4exp_config *c,
                              lie_qwen4exp_layer *l, lie_error *e) {
    static const char *const recurrent_names[] = {
        "attn_qkv.weight", "attn_gate.weight", "ssm_conv1d.weight",
        "ssm_dt.bias", "ssm_a", "ssm_beta.weight", "ssm_alpha.weight",
        "ssm_norm.weight", "ssm_out.weight"
    };
    static const char *const attention_names[] = {
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
        "attn_q_norm.weight", "attn_k_norm.weight", "indexer.q_proj.weight",
        "indexer.k_proj.weight", "indexer.q_norm.weight", "indexer.k_norm.weight"
    };
    lie_qwen4exp_tensor *refs = l->kind == LIE_QWEN4EXP_RECURRENT ? l->recurrent : l->attention;
    const char *const *names = l->kind == LIE_QWEN4EXP_RECURRENT ? recurrent_names : attention_names;
    size_t n = l->kind == LIE_QWEN4EXP_RECURRENT ? 9 : 10;
    for (size_t j = 0; j < n; ++j) {
        lie_status s = named_tensor(f, i, names[j], "", 1, &refs[j], e);
        if (s != LIE_OK) return s;
    }
    const lie_qwen4exp_tensor *dense[10];
    for (size_t j = 0; j < n; ++j) dense[j] = &refs[j];
    lie_status s = dense_tensors_supported(dense, n, e);
    if (s != LIE_OK) return s;
    if (l->kind == LIE_QWEN4EXP_RECURRENT) {
        const uint64_t state = c->ssm_state_size;
        const uint64_t key = state * c->ssm_group_count;
        const uint64_t value = state * c->ssm_time_step_rank;
        const uint64_t conv = key * 2 + value;
        const uint64_t qkv_dims[2] = {c->hidden, key * 2 + value};
        const uint64_t gate_dims[2] = {c->hidden, value};
        const uint64_t conv_dims[2] = {c->ssm_conv_kernel, conv};
        const uint64_t vector_dims[1] = {c->ssm_time_step_rank};
        const uint64_t rate_dims[2] = {c->hidden, c->ssm_time_step_rank};
        const uint64_t norm_dims[1] = {c->ssm_state_size};
        const uint64_t out_dims[2] = {c->ssm_inner_size, c->hidden};
        if (!shape_or_fail(&l->recurrent[0], 2, qkv_dims, e,
                           "Qwen4Exp recurrent QKV dimensions differ") ||
            !shape_or_fail(&l->recurrent[1], 2, gate_dims, e,
                           "Qwen4Exp recurrent gate dimensions differ") ||
            !shape_or_fail(&l->recurrent[2], 2, conv_dims, e,
                           "Qwen4Exp recurrent convolution dimensions differ") ||
            !shape_or_fail(&l->recurrent[3], 1, vector_dims, e,
                           "Qwen4Exp recurrent dt dimensions differ") ||
            !shape_or_fail(&l->recurrent[4], 1, vector_dims, e,
                           "Qwen4Exp recurrent A dimensions differ") ||
            !shape_or_fail(&l->recurrent[5], 2, rate_dims, e,
                           "Qwen4Exp recurrent beta dimensions differ") ||
            !shape_or_fail(&l->recurrent[6], 2, rate_dims, e,
                           "Qwen4Exp recurrent alpha dimensions differ") ||
            !shape_or_fail(&l->recurrent[7], 1, norm_dims, e,
                           "Qwen4Exp recurrent norm dimensions differ") ||
            !shape_or_fail(&l->recurrent[8], 2, out_dims, e,
                           "Qwen4Exp recurrent output dimensions differ"))
            return LIE_INVALID;
    } else {
        const uint64_t q_dims[2] = {
            c->hidden, (uint64_t)2 * c->attention_heads * c->attention_key_length
        };
        const uint64_t kv_dims[2] = {
            c->hidden, (uint64_t)c->attention_kv_heads * c->attention_key_length
        };
        const uint64_t output_dims[2] = {
            (uint64_t)c->attention_heads * c->attention_value_length, c->hidden
        };
        const uint64_t attention_norm_dims[1] = {c->attention_key_length};
        const uint64_t index_q_dims[2] = {
            c->hidden, (uint64_t)c->qsa_heads * c->qsa_key_length
        };
        const uint64_t index_k_dims[2] = {c->hidden, c->qsa_key_length};
        const uint64_t index_norm_dims[1] = {c->qsa_key_length};
        if (!shape_or_fail(&l->attention[0], 2, q_dims, e,
                           "Qwen4Exp attention Q/gate dimensions differ") ||
            !shape_or_fail(&l->attention[1], 2, kv_dims, e,
                           "Qwen4Exp attention K dimensions differ") ||
            !shape_or_fail(&l->attention[2], 2, kv_dims, e,
                           "Qwen4Exp attention V dimensions differ") ||
            !shape_or_fail(&l->attention[3], 2, output_dims, e,
                           "Qwen4Exp attention output dimensions differ") ||
            !shape_or_fail(&l->attention[4], 1, attention_norm_dims, e,
                           "Qwen4Exp attention Q norm dimensions differ") ||
            !shape_or_fail(&l->attention[5], 1, attention_norm_dims, e,
                           "Qwen4Exp attention K norm dimensions differ") ||
            !shape_or_fail(&l->attention[6], 2, index_q_dims, e,
                           "Qwen4Exp indexer Q dimensions differ") ||
            !shape_or_fail(&l->attention[7], 2, index_k_dims, e,
                           "Qwen4Exp indexer K dimensions differ") ||
            !shape_or_fail(&l->attention[8], 1, index_norm_dims, e,
                           "Qwen4Exp indexer Q norm dimensions differ") ||
            !shape_or_fail(&l->attention[9], 1, index_norm_dims, e,
                           "Qwen4Exp indexer K norm dimensions differ"))
            return LIE_INVALID;
    }
    return LIE_OK;
}

static lie_status bind_ple(const lie_gguf_file *f, uint32_t i,
                           const lie_qwen4exp_config *c,
                           lie_qwen4exp_layer *l, lie_error *e) {
    static const char *const names[] = {
        "ple_key.weight", "ple_value.weight", "ple_norm_key.weight",
        "ple_norm_query.weight", "ple_norm_conv.weight", "ple_conv1d.weight"
    };
    for (size_t j = 0; j < sizeof(names) / sizeof(names[0]); ++j) {
        lie_status s = named_tensor(f, i, names[j], "", 1, &l->ple[j], e);
        if (s != LIE_OK) return s;
    }
    const uint64_t hc_dim = (uint64_t)c->hidden * c->hc_streams;
    const uint64_t key_dims[2] = {c->hidden, hc_dim};
    const uint64_t value_dims[2] = {c->hidden, c->hidden};
    const uint64_t conv_dims[2] = {c->ple_kernel, hc_dim};
    if (!shape_or_fail(&l->ple[0], 2, key_dims, e,
                       "Qwen4Exp PLE key dimensions differ") ||
        !shape_or_fail(&l->ple[1], 2, value_dims, e,
                       "Qwen4Exp PLE value dimensions differ") ||
        !hc_norm_shape_or_fail(&l->ple[2], c, e,
                       "Qwen4Exp PLE key norm dimensions differ") ||
        !hc_norm_shape_or_fail(&l->ple[3], c, e,
                       "Qwen4Exp PLE query norm dimensions differ") ||
        !hc_norm_shape_or_fail(&l->ple[4], c, e,
                       "Qwen4Exp PLE conv norm dimensions differ") ||
        !shape_or_fail(&l->ple[5], 2, conv_dims, e,
                       "Qwen4Exp PLE convolution dimensions differ"))
        return LIE_INVALID;
    const lie_qwen4exp_tensor *dense[] = {
        &l->ple[0], &l->ple[1], &l->ple[2],
        &l->ple[3], &l->ple[4], &l->ple[5]
    };
    return dense_tensors_supported(dense, sizeof(dense) / sizeof(dense[0]), e);
}

lie_status lie_qwen4exp_gguf_q2_open(const lie_gguf_file *f,
                                      lie_qwen4exp_gguf **out, lie_error *e) {
    if (!f || !out || *out)
        return fail(e, LIE_INVALID, "Invalid Qwen4Exp GGUF binder arguments");
    lie_status s = lie_gguf_file_check(f, e);
    if (s != LIE_OK) return s;
    lie_qwen4exp_gguf *m = calloc(1, sizeof(*m));
    if (!m) return fail(e, LIE_RESOURCE_LIMIT, "Cannot allocate Qwen4Exp GGUF catalogue");
    m->file = f;
    s = parse_config(f, &m->config, e);
    if (s != LIE_OK) goto failed;
    s = bind_global(f, m, e);
    if (s != LIE_OK) goto failed;
    uint32_t compress[LIE_QWEN4EXP_Q2_LAYERS + 1];
    s = metadata_array_u32(f, "qwen4exp.attention.compress_ratios", compress,
                           sizeof(compress) / sizeof(compress[0]), m->config.stored_layers, e);
    if (s != LIE_OK) goto failed;
    for (uint32_t i = 0; i < m->config.trunk_layers; ++i) {
        lie_qwen4exp_layer *l = &m->layer[i];
        l->kind = compress[i] ? LIE_QWEN4EXP_QSA_ATTENTION : LIE_QWEN4EXP_RECURRENT;
        s = bind_hc(f, i, &m->config, l, e); if (s != LIE_OK) goto failed;
        s = bind_branch(f, i, &m->config, l, e); if (s != LIE_OK) goto failed;
        s = bind_moe(f, i, &m->config, l, e); if (s != LIE_OK) goto failed;
        if (i == m->config.ple_layer) {
            s = bind_ple(f, i, &m->config, l, e);
            if (s != LIE_OK) goto failed;
        }
    }
    s = lie_gguf_file_check(f, e);
    if (s != LIE_OK) goto failed;
    *out = m;
    return LIE_OK;
failed:
    free(m);
    return s;
}

lie_status lie_qwen4exp_ngram_options(const lie_qwen4exp_gguf *model,
                                      lie_qwen_ngram_options *out,lie_error *e) {
    if(!model || !out)
        return fail(e,LIE_INVALID,"Missing Qwen4Exp n-gram option destination");
    const lie_qwen4exp_config *q=&model->config;
    if(q->ple_ngram_size<2 || q->ple_ngram_size>LIE_QWEN4EXP_NGRAM_ORDER ||
       !q->ple_heads_per_ngram || q->ple_heads>LIE_QWEN_NGRAM_HEADS ||
       (uint64_t)q->ple_heads!=(uint64_t)(q->ple_ngram_size-1u)*q->ple_heads_per_ngram ||
       q->ple_eos>INT32_MAX)
        return fail(e,LIE_INVALID,"Qwen4Exp PLE geometry cannot map to the shared n-gram planner");
    lie_qwen_ngram_options value;
    lie_qwen_ngram_options_init(&value);
    value.order=q->ple_ngram_size;
    value.heads_per_order=q->ple_heads_per_ngram;
    value.eos_token=q->ple_eos;
    memcpy(value.multipliers,q->ple_layer_multipliers,
           (size_t)q->ple_ngram_size*sizeof(value.multipliers[0]));
    for(uint32_t h=0;h<q->ple_heads;++h) {
        if(!q->ple_head_vocab_sizes[h] || q->ple_head_vocab_sizes[h]>UINT32_MAX ||
           q->ple_head_offsets[h]>UINT32_MAX ||
           q->ple_head_vocab_sizes[h]>UINT32_MAX-q->ple_head_offsets[h])
            return fail(e,LIE_INVALID,"Qwen4Exp PLE row range cannot map to the shared n-gram planner");
        value.vocab[h]=(uint32_t)q->ple_head_vocab_sizes[h];
        value.offsets[h]=(uint32_t)q->ple_head_offsets[h];
    }
    *out=value;
    return LIE_OK;
}

lie_status lie_qwen4exp_state_config(const lie_qwen4exp_gguf *model,
                                      lie_qwen_mlx_config *out,lie_error *e) {
    if(!model || !out)
        return fail(e,LIE_INVALID,"Missing Qwen4Exp state configuration input");
    const lie_qwen4exp_config *q=&model->config;
    if(q->trunk_layers!=LIE_QWEN4EXP_Q2_LAYERS ||
       q->stored_layers!=q->trunk_layers+q->predictor_layers ||
       q->predictor_layers!=1 || q->hidden!=2560 || q->vocabulary==0 ||
       q->context_length!=262144 || q->hc_streams!=4 || q->hc_low_rank!=320 ||
       q->ssm_group_count!=16 || q->ssm_time_step_rank!=48 ||
       q->ssm_state_size!=128 || q->ssm_conv_kernel!=4 ||
       q->attention_heads!=24 || q->attention_kv_heads!=2 ||
       q->attention_key_length!=256 || q->attention_value_length!=256 ||
       q->qsa_heads!=4 || q->qsa_key_length!=128 || q->qsa_top_k!=2048 ||
       q->ple_ngram_size!=3 || q->ple_heads_per_ngram!=8 || q->ple_kernel!=4 ||
       q->ple_layer>=q->trunk_layers || !q->ple_eos || q->ple_eos>=q->vocabulary)
        return fail(e,LIE_INVALID,"Qwen4Exp state geometry is outside the validated Antirez Q2 profile");
    lie_qwen_mlx_config c={0};
    c.hidden=q->hidden;c.layers=q->trunk_layers;c.vocab=q->vocabulary;
    c.context=q->context_length;c.heads=q->attention_heads;
    c.kv_heads=q->attention_kv_heads;c.head_dim=q->attention_key_length;
    c.rotary_dim=q->rope_dimension;c.rms_epsilon=q->rms_epsilon;
    c.rope_theta=q->rope_freq_base;c.key_heads=q->ssm_group_count;
    c.value_heads=q->ssm_time_step_rank;c.key_dim=q->ssm_state_size;
    c.value_dim=q->ssm_state_size;c.conv_kernel=q->ssm_conv_kernel;
    c.experts=q->experts;c.top_k=q->experts_used;c.moe_width=q->expert_width;
    c.shared_width=q->shared_expert_width;c.hc_streams=q->hc_streams;
    c.hc_lowrank=q->hc_low_rank;c.index_heads=q->qsa_heads;
    c.index_kv_heads=1;c.index_dim=q->qsa_key_length;
    c.index_budget=q->qsa_top_k;c.index_ratio=4;
    c.ple_count=1;c.ple_layers[0]=q->ple_layer;c.ple_dim=q->ple_dimension;
    c.ple_kernel=q->ple_kernel;c.ngram_size=q->ple_ngram_size;
    c.ngram_heads=q->ple_heads_per_ngram;c.ple_eos=q->ple_eos;
    for(uint32_t i=0;i<q->trunk_layers;++i) {
        const lie_qwen4exp_layer *layer=&model->layer[i];
        if(layer->kind==LIE_QWEN4EXP_RECURRENT)c.layer_types[i]=LIE_QWEN_LINEAR;
        else if(layer->kind==LIE_QWEN4EXP_QSA_ATTENTION)c.layer_types[i]=LIE_QWEN_ATTENTION;
        else return fail(e,LIE_INVALID,"Qwen4Exp layer schedule contains an unknown kind");
    }
    *out=c;
    return LIE_OK;
}

void lie_qwen4exp_gguf_close(lie_qwen4exp_gguf **out) {
    if (!out || !*out) return;
    free(*out);
    *out = NULL;
}

const lie_qwen4exp_config *lie_qwen4exp_gguf_config(const lie_qwen4exp_gguf *m) {
    return m ? &m->config : NULL;
}

const lie_qwen4exp_global *lie_qwen4exp_gguf_global(const lie_qwen4exp_gguf *m) {
    return m ? &m->global : NULL;
}

const lie_qwen4exp_layer *lie_qwen4exp_gguf_layer(const lie_qwen4exp_gguf *m,
                                                   uint32_t layer) {
    return m && layer < m->config.trunk_layers ? &m->layer[layer] : NULL;
}

const lie_gguf_file *lie_qwen4exp_gguf_file(const lie_qwen4exp_gguf *m) {
    return m ? m->file : NULL;
}
