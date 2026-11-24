/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_attention.h"
#include "deepseek41_device_internal.h"

bool lie_deepseek41_attention_plan_make(const lie_deepseek41_attention_request *r,
    lie_deepseek41_attention_plan *out) {
    if (!r || !out || !r->rows || (!r->prefill && r->rows != 1u) ||
        !r->heads || r->heads > LIE_DEEPSEEK41_HEADS ||
        r->start >= LIE_DEEPSEEK41_PHYSICAL_CONTEXT ||
        r->rows > LIE_DEEPSEEK41_PHYSICAL_CONTEXT - r->start || r->ratio > 2u)
        return false;
    const uint32_t frontier = r->start + r->rows;
    const uint32_t previous = r->start < LIE_DEEPSEEK41_RAW_WINDOW
        ? r->start : LIE_DEEPSEEK41_RAW_WINDOW - 1u;
    if (r->raw_rows < r->rows + previous || r->raw_rows > frontier ||
        r->raw_capacity < r->raw_rows || r->raw_capacity > LIE_DEEPSEEK41_PHYSICAL_CONTEXT ||
        r->raw_ring_start >= r->raw_capacity ||
        r->compressed_rows != (r->ratio ? frontier / r->ratio : 0u))
        return false;
    const uint32_t top = r->compressed_rows < LIE_DEEPSEEK41_POSITION_TOPK
        ? r->compressed_rows : LIE_DEEPSEEK41_POSITION_TOPK;
    if ((!r->selected_stride && r->compressed_rows > top) ||
        (r->selected_stride && (!top || r->selected_stride < top ||
            r->selected_stride > LIE_DEEPSEEK41_POSITION_TOPK ||
            (!r->prefill && r->selected_stride != top) ||
            (r->rows > 1u && r->selected_stride != LIE_DEEPSEEK41_POSITION_TOPK))))
        return false;
    const uint64_t vector_bytes = LIE_DEEPSEEK41_HEAD_WIDTH * sizeof(float);
    const uint64_t query_bytes = (uint64_t)r->rows * r->heads * vector_bytes;
    const uint64_t raw_bytes = (uint64_t)r->raw_capacity * vector_bytes;
    const uint64_t compressed_bytes = (uint64_t)r->compressed_rows * vector_bytes;
    const uint64_t selected_bytes = (uint64_t)r->rows * r->selected_stride * sizeof(uint32_t);
    if (query_bytes > SIZE_MAX || raw_bytes > SIZE_MAX ||
        compressed_bytes > SIZE_MAX || selected_bytes > SIZE_MAX)
        return false;

    const uint32_t heads_per_block = r->selected_stride ? 32u : 8u;
    const bool batched = r->rows > 1u;
    *out = (lie_deepseek41_attention_plan){
        .query_bytes = (size_t)query_bytes, .raw_bytes = (size_t)raw_bytes,
        .compressed_bytes = (size_t)compressed_bytes, .selected_bytes = (size_t)selected_bytes,
        .sink_bytes = (size_t)r->heads * sizeof(float),
        .sorted_bytes = batched ? (size_t)selected_bytes : 0,
        .sort = {batched && selected_bytes ? r->rows : 0, 1, 1, LIE_DEEPSEEK41_POSITION_TOPK},
        .attention = {r->rows, batched ? (r->heads + heads_per_block - 1u) / heads_per_block : r->heads,
                      1, batched ? 32u * heads_per_block : 256u}
    };
    return true;
}

bool lie_deepseek41_attention_bind(const lie_deepseek41_attention_request *r,
    const lie_deepseek41_attention_buffers *b, lie_deepseek41_attention_plan *out) {
    lie_deepseek41_attention_plan plan;
    if (!b || !out || !lie_deepseek41_attention_plan_make(r, &plan))
        return false;
    const lie_deepseek41_device_span spans[] = {
        b->queries, b->raw_kv, b->compressed_kv, b->selected, b->sinks, b->output, b->sorted
    };
    const size_t need[] = {
        plan.query_bytes, plan.raw_bytes, plan.compressed_bytes, plan.selected_bytes,
        plan.sink_bytes, plan.query_bytes, plan.sorted_bytes
    };
    const size_t vectors = r->rows > 1u ? 4u * _Alignof(float) : _Alignof(float);
    const size_t alignment[] = {
        vectors, vectors, vectors, _Alignof(uint32_t), _Alignof(float), vectors, _Alignof(uint32_t)
    };
    if (!lie_deepseek41_spans_valid(spans, need, alignment, 7))
        return false;
    *out = plan;
    return true;
}
