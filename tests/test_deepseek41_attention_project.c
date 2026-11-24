/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_hc_attention.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static uint32_t dispatches;
static uint32_t fail_at;
static bool seen_attention;
static bool seen_grouped;
static uintptr_t cursor = 0x100000u;

static lie_deepseek41_device_span geometry_span(size_t bytes) {
    assert(bytes && cursor < UINTPTR_MAX - bytes - 64u);
    const lie_deepseek41_device_span span = {(void *)cursor, bytes};
    cursor += (bytes + 63u) & ~(size_t)63u;
    return span;
}

bool lie_hip_deepseek41_dense(const lie_deepseek41_dense_request *r,
    const lie_deepseek41_dense_buffers *b, void *stream) {
    lie_deepseek41_dense_plan p;
    assert(stream == &dispatches && lie_deepseek41_dense_bind(r, b, &p));
    if (r->groups == 8u) {
        assert(seen_attention && r->inputs == 4096u && r->outputs == 1024u);
        assert(r->round_bf16);
        seen_grouped = true;
    } else if (r->outputs == 32768u) {
        assert(!seen_attention && !r->round_bf16 && r->inputs == 1280u);
    }
    return ++dispatches != fail_at;
}

bool lie_hip_deepseek41_rms(const lie_deepseek41_rms_request *r,
    const lie_deepseek41_dense_buffers *b, void *stream) {
    lie_deepseek41_rms_plan p;
    assert(stream == &dispatches && lie_deepseek41_rms_bind(r, b, &p));
    assert(!seen_attention && r->round_bf16);
    return ++dispatches != fail_at;
}

bool lie_hip_deepseek41_attention_layer(const lie_deepseek41_config *config,
    const lie_deepseek41_attention_layer_request *r, const lie_deepseek41_attention_layer_buffers *b,
    void *stream) {
    lie_deepseek41_attention_layer_binding p;
    assert(stream == &dispatches && lie_deepseek41_attention_layer_bind(config, r, b, &p));
    assert(dispatches > 6u && p.layer.refresh_selection);
    seen_attention = true;
    return ++dispatches != fail_at;
}

bool lie_hip_deepseek41_hc_prepare(const lie_deepseek41_hc_prepare_request *r,
    const lie_deepseek41_hc_prepare_buffers *b, void *stream) {
    lie_deepseek41_hc_prepare_plan plan;
    assert(stream == &dispatches && dispatches == 0u && r->previous == LIE_DEEPSEEK41_HC_SPLIT);
    assert(lie_deepseek41_hc_prepare_bind(r, b, &plan) && plan.previous_stride == 24u);
    return ++dispatches != fail_at;
}

bool lie_hip_deepseek41_hc_expand(const lie_deepseek41_hc_expand_request *r,
    const lie_deepseek41_hc_expand_buffers *b, void *stream) {
    lie_gpu_launch_grid grid;
    assert(stream == &dispatches && dispatches == 14u && seen_attention && seen_grouped);
    assert(!r->add && lie_deepseek41_hc_expand_bind(r, b, &grid));
    return ++dispatches != fail_at;
}

static void tensor(lie_deepseek41_tensor *slot, lie_gguf_tensor_info *info,
                   uint32_t type, uint32_t width, uint32_t output) {
    uint32_t block, bytes;
    assert(lie_gguf_type_geometry(type, &block, &bytes, NULL) == LIE_OK);
    *info = (lie_gguf_tensor_info){
        .type = type, .rank = output ? 2u : 1u, .dimensions = {width, output},
        .data_bytes = (uint64_t)(width / block) * bytes * (output ? output : 1u)
    };
    slot->info = info;
}

static void synthetic_catalog(lie_deepseek41_gguf_catalog *c,
                              lie_gguf_tensor_info backing[LIE_DEEPSEEK41_ATTN_WEIGHT_COUNT]) {
    c->abi_version = LIE_DEEPSEEK41_GGUF_ABI;
    c->struct_bytes = sizeof(*c);
    c->config = (lie_deepseek41_config){
        .abi_version = LIE_DEEPSEEK41_CONFIG_ABI, .struct_bytes = sizeof(c->config),
        .layers = LIE_DEEPSEEK41_LAYERS, .hidden = 5120u, .context = LIE_DEEPSEEK41_PHYSICAL_CONTEXT,
        .head_dim = 512u, .index_head_dim = 128u, .sliding_window = 128u,
        .query_rank = 1280u, .output_rank = 1024u, .output_groups = 8u,
        .kv_source_layers = {2, 8, 14, 20}, .index_source_layers = {2, 8, 14, 20, 24, 28, 32, 36}
    };
    for (uint32_t i = 2; i < LIE_DEEPSEEK41_LAYERS; ++i)
        c->config.compression_ratios[i] = i < 20 ? 2u : 1u;
    lie_deepseek41_layer_tensors *l = &c->layers[2];
    size_t i = 0;
#define SET(name, type, k, n) tensor(&l->name, &backing[i++], type, k, n)
    SET(attn_norm, LIE_GGUF_F32, 5120, 0);
    SET(attn_q_a, LIE_GGUF_Q8_0, 5120, 1280);
    SET(attn_q_a_norm, LIE_GGUF_F32, 1280, 0);
    SET(attn_q_b, LIE_GGUF_Q8_0, 1280, 32768);
    SET(attn_kv, LIE_GGUF_Q8_0, 5120, 512);
    SET(attn_kv_a_norm, LIE_GGUF_F32, 512, 0);
    SET(attn_compressor_kv, LIE_GGUF_F16, 5120, 512);
    SET(attn_compressor_gate, LIE_GGUF_F16, 5120, 512);
    SET(attn_compressor_norm, LIE_GGUF_F32, 512, 0);
    SET(indexer_attn_k, LIE_GGUF_F16, 512, 128);
    SET(indexer_k_norm, LIE_GGUF_F32, 128, 0);
    SET(indexer_attn_q_b, LIE_GGUF_F16, 1280, 4096);
    SET(indexer_proj, LIE_GGUF_F16, 5120, 32);
    SET(attn_sinks, LIE_GGUF_F32, 64, 0);
    SET(attn_output_a, LIE_GGUF_Q8_0, 4096, 8192);
    SET(attn_output_b, LIE_GGUF_Q8_0, 8192, 5120);
#undef SET
    assert(i == LIE_DEEPSEEK41_ATTN_WEIGHT_COUNT);
}

static void dense_geometry(void) {
    lie_deepseek41_dense_request r = {
        .inputs = 4096u, .outputs = 1024u, .rows = 4u, .groups = 8u, .type = LIE_GGUF_Q8_0
    };
    lie_deepseek41_dense_plan p;
    assert(lie_deepseek41_dense_plan_make(&r, &p));
    assert(p.weight_row_bytes == 4352u && p.weight_bytes == 8192u * 4352u);
    assert(p.input_bytes == 4u * 32768u * sizeof(float));
    assert(p.output_bytes == 4u * 8192u * sizeof(float) && p.grid.z == 8u);
    r.inputs = 4097u;
    assert(!lie_deepseek41_dense_plan_make(&r, &p));
    r.inputs = 20480u;
    r.type = LIE_GGUF_F16;
    assert(lie_deepseek41_dense_plan_make(&r, &p));
    assert(!p.shared_bytes && p.grid.threads == 256u);
    r.rows = 1;
    assert(lie_deepseek41_dense_plan_make(&r, &p));
    assert(!p.shared_bytes && p.grid.threads == 32u && p.grid.x == r.outputs);
}

static void project_sequence(void) {
    lie_deepseek41_gguf_catalog catalog = {0};
    lie_gguf_tensor_info backing[LIE_DEEPSEEK41_ATTN_WEIGHT_COUNT];
    synthetic_catalog(&catalog, backing);
    const lie_deepseek41_attention_layer_request r = {
        .layer = 2u, .context = 4096u, .start = 1023u, .rows = 3u, .heads = 64u, .prefill = true
    };
    lie_deepseek41_attention_weight_view view;
    assert(lie_deepseek41_attention_weights_view(&catalog, &r, &view));
    lie_deepseek41_attention_project_buffers b = {0};
    for (size_t i = 0; i < LIE_DEEPSEEK41_ATTN_WEIGHT_COUNT; ++i)
        b.weight[i] = geometry_span((size_t)view.tensor[i]->data_bytes);

    b.hidden = geometry_span(3u * 5120u * sizeof(float));
    b.normalized = geometry_span(b.hidden.bytes);
    b.output = geometry_span(b.hidden.bytes);
    b.query_rank = geometry_span(3u * 1280u * sizeof(float));
    b.low = geometry_span(3u * 8192u * sizeof(float));
    b.layer.query = geometry_span(3u * 32768u * sizeof(float));
    b.layer.output = geometry_span(b.layer.query.bytes);
    b.layer.sorted = geometry_span(3u * 512u * sizeof(uint32_t));
    b.layer.select.selected = geometry_span(b.layer.sorted.bytes);
    b.layer.select.scores = geometry_span(3u * 513u * sizeof(float));
    b.layer.raw.projected = geometry_span(3u * 512u * sizeof(float));
    b.layer.raw.ring = geometry_span(128u * 512u * sizeof(float));
    b.layer.raw.prefill = geometry_span(130u * 512u * sizeof(float));
    b.layer.publish.projected_kv = geometry_span(b.layer.raw.projected.bytes);
    b.layer.publish.projected_scores = geometry_span(b.layer.raw.projected.bytes);
    b.layer.publish.previous_kv = geometry_span(512u * sizeof(float));
    b.layer.publish.previous_scores = geometry_span(512u * sizeof(float));
    b.layer.publish.latent = geometry_span(2u * 512u * sizeof(float));
    b.layer.publish.index_keys = geometry_span(2u * 128u * sizeof(float));
    b.layer.publish.compressed_cache = geometry_span(513u * 512u * sizeof(float));
    b.layer.publish.index_cache = geometry_span(513u * 128u * sizeof(float));
    b.layer.index_queries = geometry_span(3u * 4096u * sizeof(float));
    b.layer.index_weights = geometry_span(3u * 32u * sizeof(float));

    assert(lie_hip_deepseek41_attention_project(&catalog, &r, &b, &dispatches));
    assert(dispatches == 13u && seen_attention && seen_grouped);
    dispatches = 0;
    seen_attention = false;
    fail_at = 3u;
    assert(!lie_hip_deepseek41_attention_project(&catalog, &r, &b, &dispatches));
    assert(dispatches == 3u && !seen_attention);
    fail_at = 0;
    dispatches = 0;
    b.weight[LIE_DEEPSEEK41_ATTN_QUERY_A].bytes -= 2u;
    assert(!lie_hip_deepseek41_attention_project(&catalog, &r, &b, &dispatches));
    assert(dispatches == 0);
    b.weight[LIE_DEEPSEEK41_ATTN_QUERY_A].bytes += 2u;
    b.low = b.normalized;
    b.low.bytes = 3u * 8192u * sizeof(float);
    assert(!lie_hip_deepseek41_attention_project(&catalog, &r, &b, &dispatches));
    assert(dispatches == 0);
    b.low = geometry_span(3u * 8192u * sizeof(float));

    catalog.config.hyper_connections = LIE_DEEPSEEK41_HC_CHANNELS;
    catalog.config.sinkhorn_iterations = LIE_DEEPSEEK41_HC_SINKHORN_ITERATIONS;
    lie_gguf_tensor_info hc_info[3];
    tensor(&catalog.layers[2].hc_attn_fn, &hc_info[0], LIE_GGUF_F16, 20480u, 24u);
    tensor(&catalog.layers[2].hc_attn_scale, &hc_info[1], LIE_GGUF_F32, 3u, 0);
    tensor(&catalog.layers[2].hc_attn_base, &hc_info[2], LIE_GGUF_F32, 24u, 0);
    const size_t residual_bytes = 3u * 20480u * sizeof(float);
    const size_t split_bytes = 3u * 24u * sizeof(float);
    lie_deepseek41_hc_attention_buffers hc = {
        .attention = b, .output_residual = geometry_span(residual_bytes),
        .hc = {
            .residual = geometry_span(residual_bytes), .prior = geometry_span(split_bytes),
            .flat_norm = geometry_span(residual_bytes), .mix = geometry_span(split_bytes),
            .split = geometry_span(split_bytes), .collapsed = b.hidden,
            .weights = {
                geometry_span((size_t)hc_info[0].data_bytes),
                geometry_span((size_t)hc_info[1].data_bytes),
                geometry_span((size_t)hc_info[2].data_bytes)
            }
        }
    };
    seen_attention = false;
    seen_grouped = false;
    assert(lie_hip_deepseek41_hc_attention(&catalog, &r, &hc, &dispatches));
    assert(dispatches == 15u);
    dispatches = 0;
    hc.hc.flat_norm.data = hc.attention.layer.query.data;
    assert(!lie_hip_deepseek41_hc_attention(&catalog, &r, &hc, &dispatches));
    assert(dispatches == 0);
}

static void real_catalog(const char *path) {
    lie_gguf_file *file = NULL;
    lie_deepseek41_gguf_catalog catalog;
    lie_error error = {{0}};
    assert(lie_gguf_open(path, &file, &error) == LIE_OK);
    assert(lie_deepseek41_gguf_catalog_read(file, &catalog, &error) == LIE_OK);
    lie_deepseek41_attention_weight_view view;
    uint32_t active = 0;
    for (uint32_t il = 0; il < LIE_DEEPSEEK41_LAYERS; ++il) {
        const lie_deepseek41_attention_layer_request r = {
            .layer = il, .context = 32768u, .start = 20000u, .rows = 3u, .heads = 64u, .prefill = true
        };
        assert(lie_deepseek41_attention_weights_view(&catalog, &r, &view));
        lie_deepseek41_hc_weight_view hc;
        assert(lie_deepseek41_hc_weights_view(&catalog, il, false, &hc));
        assert(lie_deepseek41_hc_weights_view(&catalog, il, true, &hc));
        for (size_t i = 0; i < LIE_DEEPSEEK41_ATTN_WEIGHT_COUNT; ++i)
            active += view.tensor[i] != NULL;
    }
    assert(active == 395u);
    printf("Original header: %u active attention tensors and 80 HC triples admitted across all 40 layers.\n", active);
    lie_gguf_close(&file);
}

int main(int argc, char **argv) {
    assert(argc <= 2);
    dense_geometry();
    project_sequence();
    if (argc == 2)
        real_catalog(argv[1]);
    return 0;
}
