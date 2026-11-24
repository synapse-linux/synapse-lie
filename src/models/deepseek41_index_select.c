/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_index_select.h"
#include "deepseek41_device_internal.h"

static uint32_t rows_below(const lie_deepseek41_candidate_rows *r, uint32_t threshold) {
    if (r->start + 1u >= threshold)
        return 0;
    const uint32_t prefix = threshold - r->start - 1u;
    return prefix < r->rows ? prefix : r->rows;
}

static lie_deepseek41_candidate_rows suffix(lie_deepseek41_candidate_rows rows, uint32_t skip) {
    rows.start += skip;
    rows.rows -= skip;
    return rows;
}

bool lie_deepseek41_index_select_plan_make(const lie_deepseek41_index_select_request *r,
    lie_deepseek41_index_select_plan *out) {
    lie_deepseek41_candidate_plan blocks;
    if (!r || !out || r->layer >= LIE_DEEPSEEK41_LAYERS || (!r->prefill && r->rows.rows != 1u) ||
        !lie_deepseek41_candidate_plan_make(
            &r->rows, LIE_DEEPSEEK41_CANDIDATE_BLOCK_SCORES, 0, &blocks) ||
        (r->rows.start + r->rows.rows) / r->rows.ratio > r->rows.width)
        return false;
    const uint32_t n = r->rows.rows;
    const uint32_t ratio = r->rows.ratio;
    const uint32_t short_rows = r->prefill
        ? rows_below(&r->rows, (LIE_DEEPSEEK41_POSITION_TOPK + 1u) * ratio) : 0;
    const uint32_t sparse_begin = r->layer < LIE_DEEPSEEK41_CANDIDATE_SOURCE_LAYER ? n
        : rows_below(&r->rows, (LIE_DEEPSEEK41_BLOCK_TOPK * LIE_DEEPSEEK41_CANDIDATE_BLOCK + 1u) * ratio);
    lie_deepseek41_index_select_plan plan = {
        .short_rows = short_rows, .sparse_begin = sparse_begin,
        .source = r->layer == LIE_DEEPSEEK41_CANDIDATE_SOURCE_LAYER,
        .ids_per_row = LIE_DEEPSEEK41_POSITION_TOPK,
        .score_row_bytes = (size_t)r->rows.width * sizeof(float)
    };
    if (short_rows < n) {
        lie_deepseek41_topk_plan positions;
        const lie_deepseek41_topk_request request = {
            .rows = suffix(r->rows, short_rows), .kind = LIE_DEEPSEEK41_TOPK_POSITIONS
        };
        if (!lie_deepseek41_topk_plan_make(&request, &positions))
            return false;
        plan.ids_per_row = positions.selected;
        plan.score_bytes = blocks.score_bytes;
        plan.scratch_bytes = positions.scratch_bytes;
    }
    plan.selected_bytes = (size_t)n * plan.ids_per_row * sizeof(uint32_t);

    if (sparse_begin < n || (plan.source && !r->prefill)) {
        if (r->mask_stride < blocks.blocks ||
            (uint64_t)(n - 1u) * r->mask_stride + blocks.blocks > SIZE_MAX / sizeof(float))
            return false;
        plan.mask_bytes = ((size_t)(n - 1u) * r->mask_stride + blocks.blocks) * sizeof(float);
        if (plan.source && sparse_begin < n) {
            const lie_deepseek41_topk_request request = {
                .rows = suffix(r->rows, sparse_begin), .kind = LIE_DEEPSEEK41_TOPK_BLOCKS,
                .mask_stride = r->mask_stride
            };
            lie_deepseek41_topk_plan top_blocks;
            if (!lie_deepseek41_topk_plan_make(&request, &top_blocks) ||
                top_blocks.scratch_bytes > SIZE_MAX - top_blocks.selected_bytes)
                return false;
            plan.block_score_bytes = top_blocks.score_bytes;
            const size_t needed = top_blocks.scratch_bytes + top_blocks.selected_bytes;
            if (needed > plan.scratch_bytes)
                plan.scratch_bytes = needed;
        }
    }
    *out = plan;
    return true;
}

bool lie_deepseek41_index_select_bind(const lie_deepseek41_index_select_request *r,
    const lie_deepseek41_index_select_buffers *b, lie_deepseek41_index_select_plan *out) {
    lie_deepseek41_index_select_plan plan;
    if (!b || !out || !lie_deepseek41_index_select_plan_make(r, &plan))
        return false;
    const lie_deepseek41_device_span spans[] = {
        b->scores, b->selected, b->block_scores, b->block_mask, b->scratch
    };
    const size_t need[] = {
        plan.score_bytes, plan.selected_bytes, plan.block_score_bytes, plan.mask_bytes, plan.scratch_bytes
    };
    const size_t alignment[] = {
        _Alignof(float), _Alignof(uint32_t), _Alignof(float), _Alignof(float), _Alignof(uint32_t)
    };
    if (!lie_deepseek41_spans_valid(spans, need, alignment, 5))
        return false;
    *out = plan;
    return true;
}
