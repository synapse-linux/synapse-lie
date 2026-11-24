/* SPDX-License-Identifier: MIT */
/* Metadata admission ported from independently fetched official Gufo
 * f783fedb9bea2ec7de941f6da4e02f4a4596b29e, qwen38_flash_next/config.cpp.
 * Required notices: third_party/gufo-NOTICE and third_party/gufo-LICENSE.
 * Parsing/control only; no upstream model execution or tensor payload read. */
#include "lie/qwen4exp_config.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    const lie_model_metadata *source;
    lie_error *error;
    int ok;
} reader;

static void fail(reader *r, const char *message, const char *key) {
    if (r->ok && r->error)
        snprintf(r->error->message, sizeof(r->error->message), "%s%s", message, key ? key : "");
    r->ok = 0;
}

static lie_metadata_value find(reader *r, const char *key) {
    return r->source->find(r->source->context, key, strlen(key));
}

static int equal_u32(reader *r, const char *key, uint32_t expected) {
    lie_metadata_value v = find(r, key);
    return (v.kind == LIE_METADATA_U64 && v.value.u64 == expected) ||
        (v.kind == LIE_METADATA_I64 && v.value.i64 == expected);
}

static int equal_string(reader *r, const char *key, const char *expected) {
    lie_metadata_value v = find(r, key);
    size_t n = strlen(expected);
    return v.kind == LIE_METADATA_STRING && v.count == n && v.value.string &&
        !memcmp(v.value.string, expected, n);
}

static uint32_t u32(reader *r, const char *key, int required, uint32_t fallback) {
    lie_metadata_value v = find(r, key);
    if (v.kind == LIE_METADATA_U64 && v.value.u64 <= UINT32_MAX) return (uint32_t)v.value.u64;
    if (v.kind == LIE_METADATA_I64 && v.value.i64 >= 0 && (uint64_t)v.value.i64 <= UINT32_MAX)
        return (uint32_t)v.value.i64;
    if (required || v.kind != LIE_METADATA_ABSENT) fail(r, "missing or invalid GGUF integer ", key);
    return fallback;
}

static float f32(reader *r, const char *key, float fallback) {
    lie_metadata_value v = find(r, key);
    /* Round first, just like the original GGUF F32 accessor: values slightly
     * above FLT_MAX can still round to the largest finite float. */
    if (v.kind == LIE_METADATA_F64) {
        float value = (float)v.value.f64;
        if (isfinite(value)) return value;
    }
    fail(r, "missing or invalid GGUF float ", key);
    return fallback;
}

static lie_metadata_value array(reader *r, const char *key, int required) {
    lie_metadata_value v = find(r, key), empty = {0};
    if (v.kind == LIE_METADATA_ABSENT) {
        if (required) fail(r, "missing GGUF array ", key);
        return empty;
    }
    if (v.kind != LIE_METADATA_U64_ARRAY && v.kind != LIE_METADATA_I64_ARRAY) {
        fail(r, "GGUF array must contain integers: ", key);
        return empty;
    }
    if (v.count > SIZE_MAX / sizeof(uint64_t) ||
        (v.count && ((v.kind == LIE_METADATA_U64_ARRAY && !v.value.unsigned_array) ||
                     (v.kind == LIE_METADATA_I64_ARRAY && !v.value.signed_array)))) {
        fail(r, "invalid model metadata array view ", key);
        return empty;
    }
    if (v.kind == LIE_METADATA_I64_ARRAY)
        for (size_t i = 0; i < v.count; ++i)
            if (v.value.signed_array[i] < 0) {
                fail(r, "negative GGUF array value ", key);
                return empty;
            }
    return v;
}

static uint64_t at(lie_metadata_value a, size_t i) {
    return a.kind == LIE_METADATA_U64_ARRAY ? a.value.unsigned_array[i] : (uint64_t)a.value.signed_array[i];
}

int lie_qwen4exp_config_is_linear(const lie_qwen4exp_config *c, uint32_t layer) {
    return c && c->full_attention_interval && layer < c->trunk_layers &&
        (((uint64_t)layer + 1) % c->full_attention_interval) != 0;
}

lie_status lie_qwen4exp_config_read(const lie_model_metadata *source, uint32_t flags,
                                  lie_qwen4exp_config *out, lie_error *error) {
    reader r = {source, error, 1};
    if (error) error->message[0] = 0;
    if (!source || source->abi_version != LIE_MODEL_METADATA_ABI ||
        source->struct_bytes != sizeof(*source) || !source->find || !out ||
        (flags & ~(LIE_QWEN4EXP_REQUIRE_TRUNK | LIE_QWEN4EXP_PADDED_Q2))) {
        fail(&r, "invalid model metadata source/options/output", NULL);
        return LIE_INVALID;
    }
    lie_metadata_value arch = find(&r, "general.architecture");
    if (arch.kind != LIE_METADATA_STRING || arch.count != sizeof("qwen4exp") - 1 ||
        !arch.value.string || memcmp(arch.value.string, "qwen4exp", sizeof("qwen4exp") - 1)) {
        fail(&r, "GGUF architecture is not qwen4exp", NULL);
        return LIE_INVALID;
    }
    lie_qwen4exp_config c = {0};
    c.ple_layer = UINT32_MAX;
#define U(s) u32(&r, "qwen4exp." s, 1, 0)
#define O(s, d) u32(&r, "qwen4exp." s, 0, d)
#define A(s) array(&r, "qwen4exp." s, 1)
#define F(s, d) f32(&r, "qwen4exp." s, d)
#define BAD(s) fail(&r, s, NULL)
    c.stored_layers = U("block_count");
    c.predictor_layers = O("nextn_predict_layers", 0);
    if (c.predictor_layers >= c.stored_layers) {
        BAD("nextn_predict_layers must be below block_count");
        return LIE_INVALID;
    }
    c.trunk_layers = c.stored_layers - c.predictor_layers;
    c.hidden = U("embedding_length");
    c.context_length = U("context_length");
    c.rms_epsilon = F("attention.layer_norm_rms_epsilon", 1e-6F);
    c.hc_streams = U("hyper_connection.count");
    c.hc_low_rank = U("hyper_connection.low_rank");
    c.full_attention_interval = U("full_attention_interval");
    c.attention_heads = U("attention.head_count");
    c.attention_kv_heads = U("attention.head_count_kv");
    c.attention_key_length = U("attention.key_length");
    c.attention_value_length = O("attention.value_length", c.attention_key_length);
    if (c.attention_value_length != c.attention_key_length)
        BAD("attention value length must match the supported key length");
    c.rope_dimension = U("rope.dimension_count");
    c.rope_freq_base = F("rope.freq_base", 10000000.0F);
    /* The pinned Antirez exports omit the mRoPE sections. The original
     * Qwen graph has 11/11/10 rotary pairs on the three axes. */
    uint64_t legacy_sections[4] = {11, 11, 10, 0};
    const bool original_ple =
        equal_string(&r, "ds4.qwen4.ngram.source_repository", "Qwen/Qwen3.8-Flash-Next") &&
        equal_string(&r, "ds4.qwen4.ngram.source_revision", "de4b8e4d43b917e7706784d8bb445c9af86a3540");
    const bool legacy_q2 = (flags & LIE_QWEN4EXP_PADDED_Q2) &&
        equal_u32(&r, "ds4.qwen4.down.logical_input", 640) &&
        equal_u32(&r, "ds4.qwen4.down.physical_input", 768);
    const bool legacy_q4 =
        find(&r, "ds4.qwen4.down.logical_input").kind == LIE_METADATA_ABSENT &&
        find(&r, "ds4.qwen4.down.physical_input").kind == LIE_METADATA_ABSENT &&
        equal_string(&r, "general.name", "Qwen3.8-Flash-Next Q40Routed (converted fast-pack)");
    lie_metadata_value sections;
    if (original_ple && (legacy_q2 || legacy_q4) &&
        find(&r, "qwen4exp.rope.dimension_sections").kind == LIE_METADATA_ABSENT) {
        memset(&sections, 0, sizeof(sections));
        sections.kind = LIE_METADATA_U64_ARRAY; sections.count = 4;
        sections.value.unsigned_array = legacy_sections;
    } else sections = A("rope.dimension_sections");
    if (sections.count != 4 || at(sections, 3) != 0) {
        BAD("rope.dimension_sections must contain three axes and a zero pad");
    } else {
        uint64_t sum = 0;
        for (size_t i = 0; i < 3; ++i) {
            uint64_t value = at(sections, i);
            if (!value || value > c.rope_dimension / 2) { BAD("invalid mRoPE axis dimension"); break; }
            sum += value;
            c.rope_sections[i] = (uint32_t)value;
        }
        if (sum != c.rope_dimension / 2) BAD("mRoPE sections must sum to half the rotary dimension");
    }
    c.qsa_heads = U("attention.indexer.head_count");
    c.qsa_key_length = U("attention.indexer.key_length");
    c.qsa_top_k = U("attention.indexer.top_k");
    lie_metadata_value ratios = A("attention.compress_ratios");
    if (ratios.count != c.stored_layers || !c.full_attention_interval) {
        BAD("attention.compress_ratios must describe every layer");
    } else {
        for (size_t i = 0; i < ratios.count; ++i) {
            uint64_t value = at(ratios, i);
            if (i >= c.trunk_layers) {
                if (value != 0 && value != 4) BAD("unsupported MTP attention compression ratio");
            } else if (lie_qwen4exp_config_is_linear(&c, (uint32_t)i)) {
                if (value) BAD("linear layers cannot use attention compression");
            } else if (!value || value > 4096) {
                BAD("attention compression must fit the 4096-row index ring");
            } else if (!c.compression_ratio) {
                c.compression_ratio = (uint32_t)value;
            } else if (c.compression_ratio != value) {
                BAD("attention.compress_ratios differ between attention layers");
            }
        }
    }
    c.ssm_conv_kernel = U("ssm.conv_kernel");
    c.ssm_state_size = U("ssm.state_size");
    c.ssm_group_count = U("ssm.group_count");
    c.ssm_time_step_rank = U("ssm.time_step_rank");
    c.ssm_inner_size = U("ssm.inner_size");
    c.experts = U("expert_count");
    c.experts_used = U("expert_used_count");
    c.expert_width = U("expert_feed_forward_length");
    c.down_logical_width = c.expert_width;
    c.down_physical_width = c.expert_width;
    if (flags & LIE_QWEN4EXP_PADDED_Q2) {
        int has_logical = find(&r, "ds4.qwen4.down.logical_input").kind != LIE_METADATA_ABSENT;
        int has_physical = find(&r, "ds4.qwen4.down.physical_input").kind != LIE_METADATA_ABSENT;
        if (has_logical || has_physical) {
            uint32_t logical = u32(&r, "ds4.qwen4.down.logical_input", 1, 0);
            uint32_t physical = u32(&r, "ds4.qwen4.down.physical_input", 1, 0);
            if (!has_logical || !has_physical || logical != c.expert_width || logical != 640 || physical != 768) {
                BAD("unsupported Qwen routed-down storage geometry"); return LIE_INVALID;
            }
            c.down_physical_width = physical;
        }
    }
    c.shared_expert_width = U("expert_shared_feed_forward_length");
    lie_metadata_value layers = array(&r, "qwen4exp.ple.layers", 0);
    if (layers.count > 1) {
        BAD("only one PLE layer is supported");
    } else if (layers.count == 1) {
        if (at(layers, 0) >= c.trunk_layers) { BAD("PLE layer lies outside the trunk"); return LIE_INVALID; }
        c.ple_present = 1;
        c.ple_layer = (uint32_t)at(layers, 0);
        c.ple_ngram_size = U("ple.ngram_size");
        c.ple_heads_per_ngram = U("ple.heads_per_ngram");
        c.ple_kernel = U("ple.conv_kernel");
        c.ple_eos = U("ple.eos_token_id");
        c.ple_dimension = U("embedding_length_per_layer_input");
        if (c.ple_ngram_size < 2 || c.ple_ngram_size > 3 || !c.ple_heads_per_ngram ||
            c.ple_heads_per_ngram > 16 / (c.ple_ngram_size - 1) || !c.ple_dimension || !c.ple_kernel) {
            BAD("unsupported PLE n-gram geometry");
        } else {
            c.ple_heads = (c.ple_ngram_size - 1) * c.ple_heads_per_ngram;
            lie_metadata_value mult = A("ple.layer_multipliers");
            lie_metadata_value offsets = A("ple.head_offsets");
            lie_metadata_value vocab = A("ple.head_vocab_sizes");
            if (mult.count != c.ple_ngram_size || offsets.count != c.ple_heads || vocab.count != c.ple_heads) {
                BAD("PLE hash tables must match the head count");
            } else {
                for (uint32_t i = 0; i < c.ple_ngram_size; ++i) c.ple_layer_multipliers[i] = at(mult, i);
                for (uint32_t i = 0; i < c.ple_heads; ++i) {
                    uint64_t v = at(vocab, i), offset = at(offsets, i);
                    if (!v || v > UINT32_MAX || offset > UINT32_MAX - v) {
                        BAD("PLE head range does not fit a 32-bit row index"); break;
                    }
                    c.ple_head_offsets[i] = offset;
                    c.ple_head_vocab_sizes[i] = v;
                    if (c.ple_rows < offset + v) c.ple_rows = offset + v;
                }
            }
        }
    }
    if (!r.ok) return LIE_INVALID;
    if (!c.context_length || c.context_length > INT32_MAX || c.rms_epsilon <= 0 ||
        c.rope_freq_base <= 0 || !c.hidden || c.hc_streams < 2 || !c.hc_low_rank ||
        !c.full_attention_interval || !c.attention_heads || !c.attention_kv_heads ||
        c.attention_heads % c.attention_kv_heads || !c.attention_key_length ||
        !c.rope_dimension || c.rope_dimension % 2 || c.rope_dimension > c.attention_key_length ||
        !c.qsa_heads || !c.qsa_key_length || c.rope_dimension > c.qsa_key_length ||
        !c.compression_ratio || !c.qsa_top_k || c.qsa_top_k % c.compression_ratio ||
        !c.ssm_conv_kernel || !c.ssm_state_size || !c.ssm_group_count || !c.ssm_time_step_rank ||
        c.ssm_time_step_rank % c.ssm_group_count ||
        c.ssm_inner_size != (uint32_t)(c.ssm_time_step_rank * c.ssm_state_size) ||
        !c.experts || !c.experts_used || c.experts_used > c.experts || !c.expert_width || !c.shared_expert_width) {
        BAD("qwen4exp metadata describes an unsupported shape"); return LIE_INVALID;
    }
    if (c.trunk_layers != 48 || c.predictor_layers > 1 || c.hidden != 2560 ||
        c.hc_streams != 4 || c.hc_low_rank != 320 || c.full_attention_interval != 4 ||
        c.attention_heads != 24 || c.attention_kv_heads != 2 || c.attention_key_length != 256 ||
        c.rope_dimension != 64 || c.rope_sections[0] != 11 || c.rope_sections[1] != 11 ||
        c.rope_sections[2] != 10 || c.rope_sections[3] != 0 || c.qsa_heads != 4 ||
        c.qsa_key_length != 128 || c.qsa_top_k != 2048 || c.compression_ratio != 4 ||
        c.ssm_conv_kernel != 4 || c.ssm_state_size != 128 || c.ssm_group_count != 16 ||
        c.ssm_time_step_rank != 48 || c.experts != 512 || c.experts_used != 10 ||
        c.expert_width != 640 || c.shared_expert_width != 640 ||
        (c.ple_present && (c.ple_ngram_size != 3 || c.ple_heads_per_ngram != 8 ||
                          c.ple_dimension != 160 || c.ple_kernel != 4))) {
        BAD("unsupported Qwen3.8-Flash-Next kernel geometry"); return LIE_INVALID;
    }
    if ((flags & LIE_QWEN4EXP_REQUIRE_TRUNK) && c.ple_present && !lie_qwen4exp_config_is_linear(&c, c.ple_layer)) {
        BAD("PLE layer must be a linear attention layer"); return LIE_INVALID;
    }
    c.full_attention_layers = c.trunk_layers / c.full_attention_interval;
    c.recurrent_layers = c.trunk_layers - c.full_attention_layers;
    *out = c;
    return LIE_OK;
#undef U
#undef O
#undef A
#undef F
#undef BAD
}
