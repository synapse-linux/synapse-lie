/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_attention_bounds.h"
#include <assert.h>
#include <stdlib.h>

static void test_batch_causality_and_ring(void) {
    const lie_deepseek41_attention_request r = {
        .start = 509u, .rows = 6u, .heads = 64u,
        .raw_rows = 133u, .raw_capacity = 192u, .raw_ring_start = 191u,
        .compressed_rows = 515u, .ratio = 1u, .selected_stride = 512u, .prefill = true
    };
    lie_deepseek41_attention_plan p;
    assert(lie_deepseek41_attention_plan_make(&r, &p));
    assert(p.attention.x == 6u && p.attention.y == 2u && p.attention.threads == 1024u);
    assert(p.query_bytes == 6u * 64u * 512u * sizeof(float));
    assert(p.raw_bytes == 192u * 512u * sizeof(float));
    assert(p.compressed_bytes == 515u * 512u * sizeof(float));
    assert(p.selected_bytes == 6u * 512u * sizeof(uint32_t) && p.sorted_bytes == p.selected_bytes);
    assert(p.sort.x == 6u && p.sort.threads == 512u);
    for (uint32_t row = 0; row < r.rows; ++row) {
        const lie_deepseek41_attention_bounds b = lie_deepseek41_attention_bounds_at(r, row);
        assert(b.raw_count == 128u && b.compressed_visible == 510u + row);
        assert(b.raw_first == (191u + row) % 192u);
        assert((b.raw_first + b.raw_count - 1u) % r.raw_capacity == (191u + 127u + row) % 192u);
    }

    lie_deepseek41_attention_buffers buffers = {
        .queries = {malloc(p.query_bytes), p.query_bytes},
        .raw_kv = {malloc(p.raw_bytes), p.raw_bytes},
        .compressed_kv = {malloc(p.compressed_bytes), p.compressed_bytes},
        .selected = {malloc(p.selected_bytes), p.selected_bytes},
        .sinks = {malloc(p.sink_bytes), p.sink_bytes},
        .output = {malloc(p.query_bytes), p.query_bytes},
        .sorted = {malloc(p.sorted_bytes), p.sorted_bytes}
    };
    assert(lie_deepseek41_attention_bind(&r, &buffers, &p));
    const lie_deepseek41_device_span sorted = buffers.sorted;
    buffers.sorted = buffers.selected;
    assert(!lie_deepseek41_attention_bind(&r, &buffers, &p));
    buffers.sorted = sorted;
    buffers.sorted.bytes -= sizeof(uint32_t);
    assert(!lie_deepseek41_attention_bind(&r, &buffers, &p));
    assert(p.sorted_bytes == p.selected_bytes);
    free(buffers.queries.data);
    free(buffers.raw_kv.data);
    free(buffers.compressed_kv.data);
    free(buffers.selected.data);
    free(buffers.sinks.data);
    free(buffers.output.data);
    free(buffers.sorted.data);
}

static void test_decode_and_ratio_two(void) {
    lie_deepseek41_attention_request r = {
        .start = 0, .rows = 1u, .heads = 32u,
        .raw_rows = 1u, .raw_capacity = 128u, .raw_ring_start = 127u, .ratio = 2u
    };
    lie_deepseek41_attention_plan p;
    assert(lie_deepseek41_attention_plan_make(&r, &p));
    const lie_deepseek41_attention_bounds first = lie_deepseek41_attention_bounds_at(r, 0);
    assert(first.raw_first == 127u && first.raw_count == 1u && !first.compressed_visible);
    assert(p.attention.y == 32u && p.attention.threads == 256u && !p.sort.x);
    r.start = LIE_DEEPSEEK41_PHYSICAL_CONTEXT - 1u;
    r.raw_rows = 128u;
    r.compressed_rows = LIE_DEEPSEEK41_PHYSICAL_CONTEXT / r.ratio;
    r.selected_stride = 512u;
    assert(lie_deepseek41_attention_plan_make(&r, &p));
    const lie_deepseek41_attention_bounds last = lie_deepseek41_attention_bounds_at(r, 0);
    assert(last.raw_first == 127u && last.raw_count == 128u);
    assert(last.compressed_visible == r.compressed_rows);
    assert(!p.sort.x && !p.sorted_bytes && p.selected_bytes == 512u * sizeof(uint32_t));

    r.selected_stride = 0;
    assert(!lie_deepseek41_attention_plan_make(&r, &p));
    r.selected_stride = 512u;
    r.raw_rows -= 1;
    assert(!lie_deepseek41_attention_plan_make(&r, &p));
    r.raw_rows += 1;
    r.compressed_rows -= 1;
    assert(!lie_deepseek41_attention_plan_make(&r, &p));
    assert(p.selected_bytes == 512u * sizeof(uint32_t));
}

static void test_raw_and_mixed_prefill(void) {
    lie_deepseek41_attention_request r = {
        .start = 0, .rows = 130u, .heads = 8u, .raw_rows = 130u, .raw_capacity = 256u,
        .raw_ring_start = 253u, .prefill = true
    };
    lie_deepseek41_attention_plan p;
    assert(lie_deepseek41_attention_plan_make(&r, &p));
    assert(p.attention.y == 1u && p.attention.threads == 256u && !p.sort.x && !p.compressed_bytes);
    r.ratio = 2u;
    r.compressed_rows = 65u;
    assert(lie_deepseek41_attention_plan_make(&r, &p));
    for (uint32_t row = 0; row < r.rows; ++row) {
        const uint32_t end = row + 1u, past = end > 128u ? end - 128u : 0;
        const lie_deepseek41_attention_bounds b = lie_deepseek41_attention_bounds_at(r, row);
        assert(b.raw_count == end - past && b.raw_first == (253u + past) % 256u);
        assert(b.compressed_visible == end / 2);
    }
    r.prefill = false;
    assert(!lie_deepseek41_attention_plan_make(&r, &p));
}

int main(void) {
    test_batch_causality_and_ring();
    test_decode_and_ratio_two();
    test_raw_and_mixed_prefill();
    return 0;
}
