/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_attention_bounds.h"
#include "lie/deepseek41_kv.h"
#include "lie/deepseek41_kv_publish.h"
#include <assert.h>
#include <stdlib.h>

static size_t vector_bytes(void) { return LIE_DEEPSEEK41_HEAD_WIDTH * sizeof(float); }

/* Simulate the copy geometry with one token ID per physical row. */
static void rows_copy(uint32_t *out, const uint32_t *in, lie_deepseek41_kv_copy c) {
    const size_t width = vector_bytes();
    for (size_t i = 0; i < c.bytes / width; ++i)
        out[c.destination / width + i] = in[c.source / width + i];
}

static void raw_pass(uint32_t *ring, uint32_t start, uint32_t count, bool prefill) {
    const lie_deepseek41_kv_raw_request r = {
        .start = start, .rows = count, .prefill = prefill, .compressed_layer = true
    };
    lie_deepseek41_kv_raw_plan p;
    assert(lie_deepseek41_kv_raw_plan_make(&r, &p));
    uint32_t *input = malloc((size_t)count * sizeof(*input));
    uint32_t *scratch = malloc((size_t)p.visible_rows * sizeof(*scratch));
    assert(input && scratch);
    for (uint32_t i = 0; i < count; ++i)
        input[i] = start + i;
    uint32_t *visible = prefill ? scratch : ring;
    rows_copy(visible, ring, p.read_ring[0]);
    rows_copy(visible, ring, p.read_ring[1]);
    rows_copy(visible, input, p.publish_projected);

    const lie_deepseek41_attention_request a = {
        .start = start, .rows = count, .heads = 64u, .raw_rows = p.visible_rows,
        .raw_capacity = p.visible_capacity, .raw_ring_start = p.visible_start, .prefill = prefill
    };
    lie_deepseek41_attention_plan attention;
    assert(lie_deepseek41_attention_plan_make(&a, &attention));
    for (uint32_t i = 0; i < count; ++i) {
        const lie_deepseek41_attention_bounds b = lie_deepseek41_attention_bounds_at(a, i);
        const uint32_t end = start + i + 1u;
        const uint32_t first = end > LIE_DEEPSEEK41_RAW_WINDOW ? end - LIE_DEEPSEEK41_RAW_WINDOW : 0;
        assert(b.raw_count == end - first);
        for (uint32_t j = 0; j < b.raw_count; ++j)
            assert(visible[(b.raw_first + j) % a.raw_capacity] == first + j);
    }
    rows_copy(ring, scratch, p.write_ring[0]);
    rows_copy(ring, scratch, p.write_ring[1]);
    const uint32_t end = start + count;
    const uint32_t first = end > LIE_DEEPSEEK41_RAW_WINDOW ? end - LIE_DEEPSEEK41_RAW_WINDOW : 0;
    for (uint32_t i = first; i < end; ++i)
        assert(ring[i % LIE_DEEPSEEK41_RAW_WINDOW] == i);
    free(scratch);
    free(input);
}

static void test_raw_binding(void) {
    const lie_deepseek41_kv_raw_request r = { .start = 389u, .rows = 13u, .prefill = true };
    lie_deepseek41_kv_raw_plan p;
    assert(lie_deepseek41_kv_raw_plan_make(&r, &p));
    assert(p.visible_rows == 140u && p.visible_capacity == 140u && p.visible_start == 0u);
    assert(p.read_ring[0].bytes > 0 && p.read_ring[1].bytes > 0);
    assert(p.write_ring[0].bytes > 0 && p.write_ring[1].bytes > 0);
    lie_deepseek41_kv_raw_buffers b = {
        .projected = {malloc(p.projected_bytes), p.projected_bytes},
        .ring = {malloc(p.ring_bytes), p.ring_bytes},
        .prefill = {malloc(p.prefill_bytes), p.prefill_bytes}
    };
    assert(lie_deepseek41_kv_raw_bind(&r, &b, &p));
    const lie_deepseek41_device_span scratch = b.prefill;
    b.prefill.data = b.ring.data;
    assert(!lie_deepseek41_kv_raw_bind(&r, &b, &p) && p.visible_rows == 140u);
    b.prefill = scratch;
    b.prefill.bytes -= vector_bytes();
    assert(!lie_deepseek41_kv_raw_bind(&r, &b, &p) && p.visible_rows == 140u);
    free(b.projected.data);
    free(b.ring.data);
    free(scratch.data);
}

static void test_layer_owners(void) {
    lie_deepseek41_config c = {
        .abi_version = LIE_DEEPSEEK41_CONFIG_ABI, .struct_bytes = sizeof(c),
        .layers = LIE_DEEPSEEK41_LAYERS, .context = LIE_DEEPSEEK41_PHYSICAL_CONTEXT,
        .head_dim = LIE_DEEPSEEK41_HEAD_WIDTH, .index_head_dim = LIE_DEEPSEEK41_INDEX_WIDTH,
        .sliding_window = LIE_DEEPSEEK41_RAW_WINDOW,
        .kv_source_layers = {2, 8, 14, 20},
        .index_source_layers = {2, 8, 14, 20, 24, 28, 32, 36}
    };
    for (uint32_t i = 2; i < LIE_DEEPSEEK41_LAYERS; ++i)
        c.compression_ratios[i] = i < 20u ? 2u : 1u;
    uint32_t owners = 0, selectors = 0;
    for (uint32_t i = 0; i < LIE_DEEPSEEK41_LAYERS; ++i) {
        lie_deepseek41_kv_layer layer;
        assert(lie_deepseek41_kv_layer_make(&c, i, 8193u, &layer));
        assert(layer.ring_bytes == 128u * vector_bytes());
        if (i < 2u) {
            assert(layer.owner == UINT32_MAX && layer.index_layer == UINT32_MAX && !layer.index_bytes);
            continue;
        }
        owners += layer.publishes_compressed;
        selectors += layer.selects_indices;
        assert(layer.owner == (i < 8u ? 0u : i < 14u ? 1u : i < 20u ? 2u : 3u));
        assert(layer.index_layer == (i < 20u ? c.kv_source_layers[layer.owner] : i - i % 4u));
        assert(layer.compressed_capacity == 8193u / layer.ratio);
        assert(layer.compressed_bytes == layer.compressed_capacity * vector_bytes());
        assert(layer.index_bytes == layer.compressed_capacity * 128u * sizeof(float));
        assert(layer.carry_bytes == (layer.ratio == 2u ? vector_bytes() : 0u));
    }
    assert(owners == 4 && selectors == 8);
    lie_deepseek41_attention_layer_plan plan;
    assert(lie_deepseek41_attention_layer_plan_make(&c, 0, 8192, 0, 300, 64, true, &plan));
    assert(!plan.publish.rows && !plan.attention.ratio && !plan.refresh_selection);
    assert(plan.attention.raw_rows == 300u && !plan.attention.selected_stride);
    assert(lie_deepseek41_attention_layer_plan_make(&c, 2, 8192, 1014, 10, 64, true, &plan));
    assert(plan.publish.rows == 10u && plan.publish.ratio == 2u && plan.refresh_selection);
    assert(plan.attention.compressed_rows == 512u && plan.attention.selected_stride == 512u);
    assert(lie_deepseek41_attention_layer_plan_make(&c, 3, 8192, 1014, 10, 64, true, &plan));
    assert(!plan.publish.rows && !plan.refresh_selection && plan.layer.index_layer == 2u);
    assert(plan.attention.selected_stride == 512u);
    assert(lie_deepseek41_attention_layer_plan_make(&c, 24, 8192, 255, 1, 32, false, &plan));
    assert(!plan.publish.rows && plan.refresh_selection && plan.layer.owner == 3u);
    assert(plan.attention.selected_stride == 256u && plan.attention.raw_capacity == 128u);
    assert(!lie_deepseek41_attention_layer_plan_make(&c, 24, 256, 255, 2, 32, true, &plan));
    assert(plan.attention.selected_stride == 256u);

}

static void test_compressed_publish(void) {
    lie_deepseek41_kv_publish_request r = {.start = 6u, .rows = 1u, .ratio = 2u};
    lie_deepseek41_kv_publish_plan p;
    assert(lie_deepseek41_kv_publish_plan_make(&r, &p));
    assert(p.first == 3u && p.frontier == 3u && p.rows == 0u);
    assert(p.projected_bytes == vector_bytes() && p.carry_bytes == vector_bytes());
    float kv[512], scores[512], carry[512], carry_scores[512];
    lie_deepseek41_kv_publish_buffers b = {
        .projected_kv = {kv, sizeof(kv)}, .projected_scores = {scores, sizeof(scores)},
        .previous_kv = {carry, sizeof(carry)}, .previous_scores = {carry_scores, sizeof(carry_scores)}
    };
    assert(lie_deepseek41_kv_publish_bind(&r, &b, &p));
    r.start = 7u;
    assert(!lie_deepseek41_kv_publish_bind(&r, &b, &p) && p.rows == 0u);
    assert(lie_deepseek41_kv_publish_plan_make(&r, &p));
    assert(p.rows == 1u && p.latent_offset == 3u * vector_bytes());
    assert(p.index_offset == 3u * 128u * sizeof(float));
    assert(p.compressed_cache_bytes == 4u * vector_bytes());

    float latent[512], index[128], norm[512], index_norm[128];
    uint16_t projection[128u * 512u];
    void *compressed_cache = malloc(p.compressed_cache_bytes);
    void *index_cache = malloc(p.index_cache_bytes);
    assert(compressed_cache && index_cache);
    b.latent = (lie_deepseek41_device_span){latent, sizeof(latent)};
    b.index_keys = (lie_deepseek41_device_span){index, sizeof(index)};
    b.latent_norm = (lie_deepseek41_device_span){norm, sizeof(norm)};
    b.index_projection = (lie_deepseek41_device_span){projection, sizeof(projection)};
    b.index_norm = (lie_deepseek41_device_span){index_norm, sizeof(index_norm)};
    b.compressed_cache = (lie_deepseek41_device_span){compressed_cache, p.compressed_cache_bytes};
    b.index_cache = (lie_deepseek41_device_span){index_cache, p.index_cache_bytes};
    assert(lie_deepseek41_kv_publish_bind(&r, &b, &p));
    b.index_cache.bytes -= sizeof(float);
    assert(!lie_deepseek41_kv_publish_bind(&r, &b, &p) && p.frontier == 4u);
    free(index_cache);
    free(compressed_cache);

    for (uint32_t ratio = 1; ratio <= 2; ++ratio) {
        r = (lie_deepseek41_kv_publish_request){8191u, 113u, ratio};
        lie_deepseek41_kv_publish_plan all, first, second;
        assert(lie_deepseek41_kv_publish_plan_make(&r, &all));
        r.rows = 23u;
        assert(lie_deepseek41_kv_publish_plan_make(&r, &first));
        r.start += r.rows;
        r.rows = 90u;
        assert(lie_deepseek41_kv_publish_plan_make(&r, &second));
        assert(first.first == all.first && second.frontier == all.frontier);
        assert(first.rows + second.rows == all.rows);
        assert(first.latent_offset + first.latent_bytes == second.latent_offset);
        assert(first.index_offset + first.index_bytes == second.index_offset);
        assert(second.score_bytes == (ratio == 2u ? second.projected_bytes : 0u));
    }
}

int main(void) {
    uint32_t ring[LIE_DEEPSEEK41_RAW_WINDOW];
    for (uint32_t i = 0; i < LIE_DEEPSEEK41_RAW_WINDOW; ++i)
        ring[i] = UINT32_MAX;
    raw_pass(ring, 0, 1, false);
    raw_pass(ring, 1, 190, true);
    raw_pass(ring, 191, 65, true);
    raw_pass(ring, 256, 1, false);
    raw_pass(ring, 257, 1, true);
    raw_pass(ring, 258, 133, true);
    raw_pass(ring, 391, 1, false);
    for (uint32_t i = LIE_DEEPSEEK41_PHYSICAL_CONTEXT - 129u;
         i < LIE_DEEPSEEK41_PHYSICAL_CONTEXT - 1u; ++i)
        ring[i % LIE_DEEPSEEK41_RAW_WINDOW] = i;
    raw_pass(ring, LIE_DEEPSEEK41_PHYSICAL_CONTEXT - 1u, 1, false);
    test_raw_binding();
    test_layer_owners();
    test_compressed_publish();
    return 0;
}
