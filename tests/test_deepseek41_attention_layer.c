/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_attention_layer.h"
#include <assert.h>
#include <stdlib.h>
#include <string.h>

static char calls[16], reject;
static size_t count;

static bool record(char op) {
    assert(count + 1u < sizeof(calls));
    calls[count++] = op;
    calls[count] = '\0';
    return op != reject;
}

bool lie_hip_deepseek41_rope(const lie_deepseek41_rope_request *r,
    lie_deepseek41_device_span span, void *stream) {
    assert(stream == calls && span.data);
    assert(r->inverse == r->round_before_rotation);
    return record(r->inverse ? 'O' : 'Q');
}

bool lie_hip_deepseek41_kv_raw_prepare(const lie_deepseek41_kv_raw_request *r,
    const lie_deepseek41_kv_raw_buffers *b, void *stream) {
    assert(stream == calls && r->rows && b->ring.data);
    return record('R');
}

bool lie_hip_deepseek41_kv_publish(const lie_deepseek41_kv_publish_request *r,
    const lie_deepseek41_kv_publish_buffers *b, void *stream) {
    assert(stream == calls && r->ratio == 1u && b->compressed_cache.data);
    return record('P');
}

bool lie_hip_deepseek41_index_batch(const lie_deepseek41_index_select_request *r,
    const lie_deepseek41_index_batch_buffers *b, void *stream) {
    assert(stream == calls && r->rows.width == 16387u && b->keys.data && b->select.selected.data);
    return record('I');
}

bool lie_hip_deepseek41_attention(const lie_deepseek41_attention_request *r,
    const lie_deepseek41_attention_buffers *b, void *stream) {
    assert(stream == calls && b->raw_kv.data && b->queries.data);
    if (r->ratio)
        assert(r->selected_stride == 512u && b->selected.data);
    return record('A');
}

bool lie_hip_deepseek41_kv_raw_finish(const lie_deepseek41_kv_raw_request *r,
    const lie_deepseek41_kv_raw_buffers *b, void *stream) {
    assert(stream == calls && r->prefill && b->prefill.data);
    return record('F');
}

typedef struct {
    void *owned[32];
    size_t count;
} allocations;

static lie_deepseek41_device_span allocate(allocations *a, size_t bytes) {
    assert(a->count < sizeof(a->owned) / sizeof(*a->owned) && bytes);
    void *ptr = malloc(bytes);
    assert(ptr);
    a->owned[a->count++] = ptr;
    return (lie_deepseek41_device_span){ptr, bytes};
}

int main(void) {
    lie_deepseek41_config c = {
        .abi_version = LIE_DEEPSEEK41_CONFIG_ABI, .struct_bytes = sizeof(c),
        .layers = LIE_DEEPSEEK41_LAYERS, .context = LIE_DEEPSEEK41_PHYSICAL_CONTEXT,
        .head_dim = LIE_DEEPSEEK41_HEAD_WIDTH, .index_head_dim = LIE_DEEPSEEK41_INDEX_WIDTH,
        .sliding_window = LIE_DEEPSEEK41_RAW_WINDOW,
        .kv_source_layers = {2, 8, 14, 20}, .index_source_layers = {2, 8, 14, 20, 24, 28, 32, 36}
    };
    for (uint32_t i = 2; i < c.layers; ++i)
        c.compression_ratios[i] = i < 20 ? 2u : 1u;
    lie_deepseek41_attention_layer_request r = {
        .layer = 20u, .context = 32768u, .start = 16384u, .rows = 3u, .heads = 64u, .prefill = true
    };

    lie_deepseek41_attention_layer_plan p;
    assert(lie_deepseek41_attention_layer_plan_make(
        &c, r.layer, r.context, r.start, r.rows, r.heads, r.prefill, &p));
    lie_deepseek41_kv_raw_plan raw;
    lie_deepseek41_kv_publish_plan pub;
    lie_deepseek41_attention_plan attn;
    lie_deepseek41_index_batch_plan index;
    assert(lie_deepseek41_kv_raw_plan_make(&p.raw, &raw));
    assert(lie_deepseek41_kv_publish_plan_make(&p.publish, &pub));
    assert(lie_deepseek41_attention_plan_make(&p.attention, &attn));
    const lie_deepseek41_index_select_request selection = {
        .rows = {p.attention.compressed_rows, r.rows, r.start, p.attention.ratio},
        .layer = r.layer, .mask_stride = 4096u, .prefill = r.prefill
    };
    assert(lie_deepseek41_index_batch_plan_make(&selection, &index));

    allocations a = {0};
    lie_deepseek41_attention_layer_buffers b = {
        .query = allocate(&a, attn.query_bytes), .output = allocate(&a, attn.query_bytes),
        .sinks = allocate(&a, attn.sink_bytes), .sorted = allocate(&a, attn.sorted_bytes),
        .raw = {
            allocate(&a, raw.projected_bytes), allocate(&a, raw.ring_bytes), allocate(&a, raw.prefill_bytes)
        },
        .publish = {
            .projected_kv = allocate(&a, pub.projected_bytes), .latent = allocate(&a, pub.latent_bytes),
            .latent_norm = allocate(&a, pub.norm_bytes), .index_norm = allocate(&a, pub.index_norm_bytes),
            .index_keys = allocate(&a, pub.index_bytes), .index_projection = allocate(&a, pub.projection_bytes),
            .compressed_cache = allocate(&a, pub.compressed_cache_bytes),
            .index_cache = allocate(&a, pub.index_cache_bytes)
        },
        .select = {
            .scores = allocate(&a, index.score_bytes), .selected = allocate(&a, index.selected_bytes),
            .block_scores = allocate(&a, index.block_score_bytes), .block_mask = allocate(&a, index.mask_bytes),
            .scratch = allocate(&a, index.scratch_bytes)
        },
        .index_queries = allocate(&a, index.query_bytes), .index_weights = allocate(&a, index.weight_bytes)
    };
    assert(lie_hip_deepseek41_attention_layer(&c, &r, &b, calls));
    assert(!strcmp(calls, "QRPIAOF"));
    count = 0;
    reject = 'P';
    assert(!lie_hip_deepseek41_attention_layer(&c, &r, &b, calls));
    assert(!strcmp(calls, "QRP"));
    reject = '\0';

    const lie_deepseek41_device_span scores = b.select.scores;
    b.select.scores = b.output;
    count = 0;
    assert(!lie_hip_deepseek41_attention_layer(&c, &r, &b, calls));
    assert(count == 0);
    b.select.scores = scores;

    r.layer = 21;
    assert(lie_hip_deepseek41_attention_layer(&c, &r, &b, calls));
    assert(!strcmp(calls, "QRAOF"));
    count = 0;
    r.layer = 24;
    assert(lie_hip_deepseek41_attention_layer(&c, &r, &b, calls));
    assert(!strcmp(calls, "QRIAOF"));

    for (size_t i = 0; i < a.count; ++i)
        free(a.owned[i]);
    return 0;
}
