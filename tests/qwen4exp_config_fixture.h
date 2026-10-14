/* SPDX-License-Identifier: MIT */
#ifndef LIE_TEST_QWEN4EXP_CONFIG_FIXTURE_H
#define LIE_TEST_QWEN4EXP_CONFIG_FIXTURE_H
#include "lie/qwen4exp_config.h"
#include <assert.h>
#include <string.h>

typedef struct { const char *key; lie_metadata_value v; } config_entry;
typedef struct {
    config_entry entries[64];
    size_t count;
    uint64_t ratios[49], sections[4], layers[2], mult[3], offsets[16], vocabs[16];
} config_fixture;

static inline lie_metadata_value config_value(lie_metadata_kind kind) {
    lie_metadata_value v;
    memset(&v, 0, sizeof(v)); v.kind = kind; return v;
}
static inline lie_metadata_value *config_entry_at(config_fixture *f, const char *key) {
    for (size_t i = 0; i < f->count; ++i) if (!strcmp(f->entries[i].key, key)) return &f->entries[i].v;
    assert(f->count < sizeof(f->entries) / sizeof(*f->entries));
    f->entries[f->count].key = key;
    return &f->entries[f->count++].v;
}
static inline void config_set_u(config_fixture *f, const char *key, uint64_t n) {
    lie_metadata_value *v = config_entry_at(f, key);
    *v = config_value(LIE_METADATA_U64); v->value.u64 = n;
}
static inline void config_set_f(config_fixture *f, const char *key, double n) {
    lie_metadata_value *v = config_entry_at(f, key);
    *v = config_value(LIE_METADATA_F64); v->value.f64 = n;
}
static inline void config_set_string(config_fixture *f, const char *key, const char *s) {
    lie_metadata_value *v = config_entry_at(f, key);
    *v = config_value(LIE_METADATA_STRING); v->value.string = s; v->count = strlen(s);
}
static inline void config_set_array(config_fixture *f, const char *key, uint64_t *p, size_t n) {
    lie_metadata_value *v = config_entry_at(f, key);
    *v = config_value(LIE_METADATA_U64_ARRAY); v->value.unsigned_array = p; v->count = n;
}
static inline lie_metadata_value config_lookup(const void *ctx, const char *key, size_t n) {
    const config_fixture *f = (const config_fixture *)ctx;
    for (size_t i = 0; i < f->count; ++i)
        if (strlen(f->entries[i].key) == n && !memcmp(f->entries[i].key, key, n)) return f->entries[i].v;
    return config_value(LIE_METADATA_ABSENT);
}
static inline lie_model_metadata config_view(const config_fixture *f) {
    lie_model_metadata view = {LIE_MODEL_METADATA_ABI, sizeof(lie_model_metadata), f, config_lookup};
    return view;
}
static inline void config_fixture_init(config_fixture *f, int ple, int predictor) {
    memset(f, 0, sizeof(*f));
    lie_metadata_value *v = config_entry_at(f, "general.architecture");
    *v = config_value(LIE_METADATA_STRING); v->value.string = "qwen4exp"; v->count = 8;
#define U(k, n) config_set_u(f, "qwen4exp." k, n)
#define A(k, p, n) config_set_array(f, "qwen4exp." k, p, n)
    U("block_count", 48 + predictor);
    U("nextn_predict_layers", predictor);
    U("embedding_length", 2560); U("context_length", 262144);
    config_set_f(f, "qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);
    U("hyper_connection.count", 4); U("hyper_connection.low_rank", 320);
    U("full_attention_interval", 4); U("attention.head_count", 24);
    U("attention.head_count_kv", 2); U("attention.key_length", 256);
    U("attention.value_length", 256); U("rope.dimension_count", 64);
    config_set_f(f, "qwen4exp.rope.freq_base", 10000000.0);
    f->sections[0] = 11; f->sections[1] = 11; f->sections[2] = 10;
    A("rope.dimension_sections", f->sections, 4);
    U("attention.indexer.head_count", 4); U("attention.indexer.key_length", 128);
    U("attention.indexer.top_k", 2048);
    for (size_t i = 0; i < 48; ++i) f->ratios[i] = (i + 1) % 4 == 0 ? 4 : 0;
    A("attention.compress_ratios", f->ratios, (size_t)(48 + predictor));
    U("ssm.conv_kernel", 4); U("ssm.state_size", 128); U("ssm.group_count", 16);
    U("ssm.time_step_rank", 48); U("ssm.inner_size", 6144);
    U("expert_count", 512); U("expert_used_count", 10);
    U("expert_feed_forward_length", 640); U("expert_shared_feed_forward_length", 640);
    if (ple) {
        f->layers[0] = 2; A("ple.layers", f->layers, 1);
        U("ple.ngram_size", 3); U("ple.heads_per_ngram", 8); U("ple.conv_kernel", 4);
        U("ple.eos_token_id", 248044); U("embedding_length_per_layer_input", 160);
        f->mult[0] = UINT64_C(0xffffffffff); f->mult[1] = 123457; f->mult[2] = 7654321;
        A("ple.layer_multipliers", f->mult, 3);
        for (size_t i = 0; i < 16; ++i) { f->offsets[i] = i * 100003; f->vocabs[i] = 100003; }
        A("ple.head_offsets", f->offsets, 16); A("ple.head_vocab_sizes", f->vocabs, 16);
    }
#undef U
#undef A
}
static inline void config_fixture_q2(config_fixture *f, int missing_rope) {
    config_fixture_init(f, 1, 1);
    config_set_u(f, "ds4.qwen4.down.logical_input", 640);
    config_set_u(f, "ds4.qwen4.down.physical_input", 768);
    config_set_string(f, "ds4.qwen4.ngram.source_repository", "Qwen/Qwen3.8-Flash-Next");
    config_set_string(f, "ds4.qwen4.ngram.source_revision", "de4b8e4d43b917e7706784d8bb445c9af86a3540");
    if (missing_rope) *config_entry_at(f, "qwen4exp.rope.dimension_sections") = config_value(LIE_METADATA_ABSENT);
}
#endif
