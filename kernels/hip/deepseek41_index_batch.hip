// SPDX-License-Identifier: MIT
// Index batch staging from antirez/ds4 b3f50180, ds4.c.
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
#include "lie/deepseek41_activation.h"
#include "lie/deepseek41_index_batch.h"
#include "deepseek41_span.hpp"

namespace {
using lie::deepseek41_hip::after;
constexpr uint32_t width = LIE_DEEPSEEK41_INDEX_WIDTH;
constexpr uint32_t heads = LIE_DEEPSEEK41_INDEX_HEADS;

bool produce_scores(const lie_deepseek41_index_batch_buffers &b,
    const lie_deepseek41_index_batch_slice &slice, void *stream) {
    const auto &r = slice.request.rows;
    const auto query = after(b.queries, slice.query_offset);
    const lie_deepseek41_rope_request rope = {width, heads, r.rows, r.start, 1, true, false, false};
    const lie_deepseek41_activation_request quantize = {
        width, r.rows * heads, LIE_DEEPSEEK41_FP4_E8M0
    };
    const lie_deepseek41_index_score_buffers score = {
        b.select.scores, query, after(b.weights, slice.weight_offset), b.keys, {}
    };
    return lie_hip_deepseek41_rope(&rope, query, stream) &&
           lie_hip_deepseek41_quantize(&quantize, query, stream) &&
           lie_hip_deepseek41_index_scores(&r, &score, stream);
}
}

extern "C" bool lie_hip_deepseek41_index_batch(const lie_deepseek41_index_select_request *r,
    const lie_deepseek41_index_batch_buffers *b, void *stream) {
    lie_deepseek41_index_batch_plan plan;
    if (!lie_deepseek41_index_batch_bind(r, b, &plan))
        return false;
    for (uint32_t row = 0; row < r->rows.rows; row += LIE_DEEPSEEK41_INDEX_BATCH_ROWS) {
        lie_deepseek41_index_batch_slice slice;
        if (!lie_deepseek41_index_batch_slice_make(r, row, &slice) ||
            (slice.score && !produce_scores(*b, slice, stream)))
            return false;
        const lie_deepseek41_index_select_buffers buffers = {
            b->select.scores, after(b->select.selected, slice.selected_offset),
            b->select.block_scores, after(b->select.block_mask, slice.mask_offset), b->select.scratch
        };
        if (!lie_hip_deepseek41_index_select(&slice.request, &buffers, stream))
            return false;
    }
    return true;
}
