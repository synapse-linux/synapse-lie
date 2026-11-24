/* SPDX-License-Identifier: MIT */
/* Independently written metadata admission from the pinned DS4
 * DeepSeek-V4.1 Flash contract (matrixfede/ds4@31a4f814).
 * Upstream notices remain in third_party/ds4-spark-top5/LICENSE. */
#include "lie/deepseek41_config.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    const lie_model_metadata *source;
    lie_error *error;
} reader;

static lie_status invalid(reader *r, const char *key) {
    if (r->error) snprintf(r->error->message, sizeof(r->error->message),
                           "unsupported DeepSeek V4.1 metadata: %s", key ? key : "source");
    return LIE_INVALID;
}

static lie_metadata_value find(reader *r, const char *key) {
    return r->source->find(r->source->context, key, strlen(key));
}

static int metadata_u64(lie_metadata_value v, uint64_t *out) {
    if (v.kind == LIE_METADATA_U64) { *out = v.value.u64; return 1; }
    if (v.kind == LIE_METADATA_I64 && v.value.i64 >= 0) {
        *out = (uint64_t)v.value.i64; return 1;
    }
    return 0;
}

static lie_status exact_u64(reader *r, const char *key, uint64_t expected) {
    uint64_t actual;
    if (!metadata_u64(find(r, key), &actual) || actual != expected)
        return invalid(r, key);
    return LIE_OK;
}

static lie_status exact_f32(reader *r, const char *key, float expected) {
    lie_metadata_value v = find(r, key);
    if (v.kind != LIE_METADATA_F64 || !isfinite(v.value.f64)) return invalid(r, key);
    const float actual = (float)v.value.f64;
    if (!isfinite(actual)) return invalid(r, key);
    const double tolerance = fmax(fabs((double)expected) * 1.0e-5, 1.0e-30);
    if (fabs((double)actual - expected) > tolerance) return invalid(r, key);
    return LIE_OK;
}

static lie_status exact_string(reader *r, const char *key, const char *expected) {
    lie_metadata_value v = find(r, key);
    const size_t bytes = strlen(expected);
    if (v.kind != LIE_METADATA_STRING || v.count != bytes || !v.value.string ||
        memcmp(v.value.string, expected, bytes)) return invalid(r, key);
    return LIE_OK;
}

static lie_status exact_array(reader *r, const char *key,
                              const uint64_t *expected, size_t count) {
    lie_metadata_value v = find(r, key);
    if ((v.kind != LIE_METADATA_U64_ARRAY && v.kind != LIE_METADATA_I64_ARRAY) ||
        v.count != count || (count &&
        ((v.kind == LIE_METADATA_U64_ARRAY && !v.value.unsigned_array) ||
         (v.kind == LIE_METADATA_I64_ARRAY && !v.value.signed_array))))
        return invalid(r, key);
    for (size_t i = 0; i < count; ++i) {
        uint64_t actual;
        if (v.kind == LIE_METADATA_U64_ARRAY) actual = v.value.unsigned_array[i];
        else {
            if (v.value.signed_array[i] < 0) return invalid(r, key);
            actual = (uint64_t)v.value.signed_array[i];
        }
        if (actual != expected[i]) return invalid(r, key);
    }
    return LIE_OK;
}

static void expected_compression(uint64_t out[LIE_DEEPSEEK41_LAYERS]) {
    for (uint32_t i = 0; i < LIE_DEEPSEEK41_LAYERS; ++i)
        out[i] = i < 2u ? 0u : i < 20u ? 2u : 1u;
}

lie_status lie_deepseek41_config_read(const lie_model_metadata *source,
                                      lie_deepseek41_config *out, lie_error *error) {
    if (error) error->message[0] = 0;
    if (!source || source->abi_version != LIE_MODEL_METADATA_ABI ||
        source->struct_bytes != sizeof(*source) || !source->find || !out)
        return invalid(&(reader){.error=error}, NULL);
    reader r = {.source=source,.error=error};
    lie_metadata_value arch = find(&r, "general.architecture");
    if (arch.kind != LIE_METADATA_STRING || arch.count != sizeof("deepseek41") - 1u ||
        !arch.value.string || memcmp(arch.value.string, "deepseek41", sizeof("deepseek41") - 1u))
        return invalid(&r, "general.architecture");

    static const struct { const char *suffix; uint64_t value; } integers[] = {
        {"vocab_size",LIE_DEEPSEEK41_VOCABULARY}, {"hidden_size",LIE_DEEPSEEK41_HIDDEN},
        {"moe_intermediate_size",LIE_DEEPSEEK41_EXPERT_WIDTH},
        {"num_hidden_layers",40}, {"num_attention_heads",64}, {"num_key_value_heads",1},
        {"head_dim",512}, {"qk_rope_head_dim",64}, {"q_lora_rank",1280},
        {"o_lora_rank",1024}, {"o_groups",8}, {"n_routed_experts",LIE_DEEPSEEK41_EXPERTS},
        {"n_shared_experts",1}, {"num_experts_per_tok",LIE_DEEPSEEK41_EXPERTS_PER_TOKEN},
        {"max_position_embeddings",LIE_DEEPSEEK41_PHYSICAL_CONTEXT}, {"sliding_window",128},
        {"index_n_heads",LIE_DEEPSEEK41_INDEX_HEADS}, {"index_head_dim",LIE_DEEPSEEK41_INDEX_WIDTH},
        {"index_topk",LIE_DEEPSEEK41_POSITION_TOPK},
        {"candidate_source_layer_id",LIE_DEEPSEEK41_CANDIDATE_SOURCE_LAYER},
        {"candidate_topk_blocks",LIE_DEEPSEEK41_BLOCK_TOPK},
        {"candidate_block_size",LIE_DEEPSEEK41_CANDIDATE_BLOCK}, {"hc_mult",LIE_DEEPSEEK41_HC_CHANNELS}, {"hc_sinkhorn_iters",LIE_DEEPSEEK41_HC_SINKHORN_ITERATIONS},
        {"rope_theta",10000}, {"compress_rope_theta",160000},
        {"engram.compressed_vocab_size",99092}
    };
    char key[96];
    for (size_t i = 0; i < sizeof(integers)/sizeof(integers[0]); ++i) {
        int n = snprintf(key, sizeof(key), "deepseek41.%s", integers[i].suffix);
        if (n < 0 || (size_t)n >= sizeof(key)) return invalid(&r,"metadata key");
        if (exact_u64(&r,key,integers[i].value)!=LIE_OK) return LIE_INVALID;
    }
    static const struct { const char *suffix; float value; } floats[] = {
        {"rms_norm_eps",LIE_DEEPSEEK41_RMS_EPSILON}, {"hc_eps",LIE_DEEPSEEK41_HC_EPSILON},
        {"swiglu_limit",LIE_DEEPSEEK41_SWIGLU_LIMIT},
        {"routed_scaling_factor",LIE_DEEPSEEK41_ROUTED_SCALE}, {"rope_scaling.factor",16.0f},
        {"rope_scaling.beta_fast",32.0f}, {"rope_scaling.beta_slow",1.0f},
        {"rope_scaling.original_max_position_embeddings",65536.0f}
    };
    for (size_t i = 0; i < sizeof(floats)/sizeof(floats[0]); ++i) {
        int n = snprintf(key,sizeof(key),"deepseek41.%s",floats[i].suffix);
        if (n < 0 || (size_t)n >= sizeof(key)) return invalid(&r,"metadata key");
        if (exact_f32(&r,key,floats[i].value)!=LIE_OK) return LIE_INVALID;
    }
    static const struct { const char *key, *value; } strings[] = {
        {"deepseek41.scoring_func","sqrtsoftplus"},
        {"deepseek41.hidden_act","silu"},
        {"deepseek41.topk_method","noaux_tc"},
        {"deepseek41.engram.encoding","e4m3_e8m0_32_row264"}
    };
    for (size_t i = 0; i < sizeof(strings)/sizeof(strings[0]); ++i)
        if (exact_string(&r,strings[i].key,strings[i].value)!=LIE_OK) return LIE_INVALID;
    uint64_t boolean;
    if (!metadata_u64(find(&r,"deepseek41.norm_topk_prob"),&boolean) || boolean!=1u)
        return invalid(&r,"deepseek41.norm_topk_prob");

    static const uint64_t kv_layers[]={2,8,14,20};
    static const uint64_t index_layers[]={2,8,14,20,24,28,32,36};
    static const uint64_t engram_layers[]={1,14};
    static const uint64_t engram_rows[]={384006168,384016682};
    uint64_t ratios[LIE_DEEPSEEK41_LAYERS];
    expected_compression(ratios);
    if (exact_array(&r,"deepseek41.kv_source_layer_ids",kv_layers,4)!=LIE_OK ||
        exact_array(&r,"deepseek41.index_source_layer_ids",index_layers,8)!=LIE_OK ||
        exact_array(&r,"deepseek41.engram.layer_ids",engram_layers,2)!=LIE_OK ||
        exact_array(&r,"deepseek41.engram.rows",engram_rows,2)!=LIE_OK ||
        exact_array(&r,"deepseek41.compress_ratios",ratios,LIE_DEEPSEEK41_LAYERS)!=LIE_OK)
        return LIE_INVALID;

    lie_deepseek41_config config = {
        .abi_version=LIE_DEEPSEEK41_CONFIG_ABI,.struct_bytes=sizeof(config),
        .layers=40,.hidden=LIE_DEEPSEEK41_HIDDEN,.vocabulary=LIE_DEEPSEEK41_VOCABULARY,.expert_width=LIE_DEEPSEEK41_EXPERT_WIDTH,
        .experts=LIE_DEEPSEEK41_EXPERTS,.experts_per_token=LIE_DEEPSEEK41_EXPERTS_PER_TOKEN,.shared_experts=1,
        .context=LIE_DEEPSEEK41_PHYSICAL_CONTEXT,.attention_heads=64,.kv_heads=1,.head_dim=512,
        .rotary_dim=64,.sliding_window=128,.query_rank=1280,.output_rank=1024,
        .output_groups=8,.index_heads=LIE_DEEPSEEK41_INDEX_HEADS,.index_head_dim=LIE_DEEPSEEK41_INDEX_WIDTH,
        .index_topk=LIE_DEEPSEEK41_POSITION_TOPK,
        .hyper_connections=LIE_DEEPSEEK41_HC_CHANNELS,.sinkhorn_iterations=LIE_DEEPSEEK41_HC_SINKHORN_ITERATIONS,.candidate_source_layer=LIE_DEEPSEEK41_CANDIDATE_SOURCE_LAYER,
        .candidate_topk_blocks=LIE_DEEPSEEK41_BLOCK_TOPK,
        .candidate_block_size=LIE_DEEPSEEK41_CANDIDATE_BLOCK,
        .rms_epsilon=LIE_DEEPSEEK41_RMS_EPSILON,.hyper_connection_epsilon=LIE_DEEPSEEK41_HC_EPSILON,
        .swiglu_limit=LIE_DEEPSEEK41_SWIGLU_LIMIT,.routed_scaling=LIE_DEEPSEEK41_ROUTED_SCALE,.rope_theta=10000.0f,
        .compressed_rope_theta=160000.0f,.rope_scale=16.0f,
        .rope_beta_fast=32.0f,.rope_beta_slow=1.0f,
        .rope_original_context=65536.0f,.norm_topk_prob=1
    };
    for (size_t i=0;i<LIE_DEEPSEEK41_LAYERS;++i) config.compression_ratios[i]=(uint32_t)ratios[i];
    for (size_t i=0;i<LIE_DEEPSEEK41_KV_SOURCE_COUNT;++i) config.kv_source_layers[i]=(uint32_t)kv_layers[i];
    for (size_t i=0;i<LIE_DEEPSEEK41_INDEX_SOURCE_COUNT;++i) config.index_source_layers[i]=(uint32_t)index_layers[i];
    for (size_t i=0;i<LIE_DEEPSEEK41_ENGRAM_COUNT;++i) {
        config.engram_layers[i]=(uint32_t)engram_layers[i]; config.engram_rows[i]=engram_rows[i];
    }
    *out=config;
    return LIE_OK;
}
