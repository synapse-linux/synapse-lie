/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_index_batch.h"
#include "deepseek41_device_internal.h"

static size_t max_bytes(size_t a, size_t b) { return a > b ? a : b; }

static bool base_valid(const lie_deepseek41_index_select_request *r) {
    return r && r->layer < LIE_DEEPSEEK41_LAYERS &&
           (r->rows.ratio == 1u || r->rows.ratio == 2u) && r->rows.rows &&
           (r->prefill || r->rows.rows == 1u) &&
           r->rows.start < LIE_DEEPSEEK41_PHYSICAL_CONTEXT &&
           r->rows.rows <= LIE_DEEPSEEK41_PHYSICAL_CONTEXT - r->rows.start &&
           r->rows.width == (r->rows.start + r->rows.rows) / r->rows.ratio;
}

static bool make_slice(const lie_deepseek41_index_select_request *batch, uint32_t row,
    lie_deepseek41_index_batch_slice *out, lie_deepseek41_index_select_plan *select) {
    const size_t query_bytes = LIE_DEEPSEEK41_INDEX_HEADS * LIE_DEEPSEEK41_INDEX_WIDTH * sizeof(float);
    const size_t weight_bytes = LIE_DEEPSEEK41_INDEX_HEADS * sizeof(float);
    const size_t left = batch->rows.rows - row;
    lie_deepseek41_index_select_request r = *batch;
    r.prefill = batch->rows.rows > 1u;
    r.rows.start += row;
    r.rows.rows = left < LIE_DEEPSEEK41_INDEX_BATCH_ROWS ? (uint32_t)left : LIE_DEEPSEEK41_INDEX_BATCH_ROWS;
    if (!lie_deepseek41_index_select_plan_make(&r, select))
        return false;
    const uint64_t mask_offset = select->mask_bytes ? (uint64_t)row * r.mask_stride * sizeof(float) : 0;
    if (row > SIZE_MAX / query_bytes || mask_offset > SIZE_MAX - select->mask_bytes)
        return false;
    *out = (lie_deepseek41_index_batch_slice){
        .request = r, .query_offset = row * query_bytes, .weight_offset = row * weight_bytes,
        .selected_offset = (size_t)row * select->ids_per_row * sizeof(uint32_t),
        .mask_offset = (size_t)mask_offset, .score = select->score_bytes != 0
    };
    return true;
}

bool lie_deepseek41_index_batch_slice_make(const lie_deepseek41_index_select_request *r,
    uint32_t row, lie_deepseek41_index_batch_slice *out) {
    lie_deepseek41_index_select_plan select;
    return out && base_valid(r) && row < r->rows.rows &&
           row % LIE_DEEPSEEK41_INDEX_BATCH_ROWS == 0u && make_slice(r, row, out, &select);
}

bool lie_deepseek41_index_batch_plan_make(const lie_deepseek41_index_select_request *r,
    lie_deepseek41_index_batch_plan *out) {
    if (!out || !base_valid(r))
        return false;
    lie_deepseek41_index_batch_plan p = {
        .query_row_bytes = LIE_DEEPSEEK41_INDEX_HEADS * LIE_DEEPSEEK41_INDEX_WIDTH * sizeof(float),
        .weight_row_bytes = LIE_DEEPSEEK41_INDEX_HEADS * sizeof(float)
    };
    if (r->rows.rows > SIZE_MAX / p.query_row_bytes)
        return false;

    for (uint32_t row = 0; row < r->rows.rows; row += LIE_DEEPSEEK41_INDEX_BATCH_ROWS) {
        lie_deepseek41_index_batch_slice slice;
        lie_deepseek41_index_select_plan select;
        if (!make_slice(r, row, &slice, &select))
            return false;
        if (slice.score) {
            lie_deepseek41_index_score_plan score;
            if (!lie_deepseek41_index_score_plan_make(&slice.request.rows, false, &score))
                return false;
            p.query_bytes = slice.query_offset + score.query_bytes;
            p.weight_bytes = slice.weight_offset + score.weight_bytes;
            p.key_bytes = score.key_bytes;
            p.score_bytes = max_bytes(p.score_bytes, score.score_bytes);
        }
        p.ids_per_row = select.ids_per_row;
        p.selected_bytes = slice.selected_offset + select.selected_bytes;
        p.mask_bytes = max_bytes(p.mask_bytes, slice.mask_offset + select.mask_bytes);
        p.block_score_bytes = max_bytes(p.block_score_bytes, select.block_score_bytes);
        p.scratch_bytes = max_bytes(p.scratch_bytes, select.scratch_bytes);
    }
    *out = p;
    return true;
}

bool lie_deepseek41_index_batch_bind(const lie_deepseek41_index_select_request *r,
    const lie_deepseek41_index_batch_buffers *b, lie_deepseek41_index_batch_plan *out) {
    lie_deepseek41_index_batch_plan p;
    if (!b || !out || !lie_deepseek41_index_batch_plan_make(r, &p))
        return false;
    const lie_deepseek41_device_span spans[] = {
        b->queries, b->weights, b->keys, b->select.scores, b->select.selected,
        b->select.block_scores, b->select.block_mask, b->select.scratch
    };
    const size_t need[] = {
        p.query_bytes, p.weight_bytes, p.key_bytes, p.score_bytes, p.selected_bytes,
        p.block_score_bytes, p.mask_bytes, p.scratch_bytes
    };
    const size_t f32 = _Alignof(float), u32 = _Alignof(uint32_t);
    const size_t alignment[] = {f32, f32, f32, f32, u32, f32, f32, u32};
    if (!lie_deepseek41_spans_valid(spans, need, alignment, sizeof(spans) / sizeof(*spans)))
        return false;
    *out = p;
    return true;
}
