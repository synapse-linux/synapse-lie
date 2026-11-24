// SPDX-License-Identifier: MIT
// Index batch routing from antirez/ds4 b3f50180, ds4.c and ds4_deepseek41_cuda.cuh.
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
#include "lie/deepseek41_index_select.h"
#include <hip/hip_runtime.h>

namespace {
constexpr uint32_t keep = LIE_DEEPSEEK41_POSITION_TOPK;
constexpr uint32_t threads = 256u;

__global__ void select_visible(uint32_t *ids, lie_deepseek41_candidate_rows r) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t row = i / keep;
    const uint32_t col = i % keep;
    if (row < r.rows && col < (r.start + row + 1u) / r.ratio)
        ids[i] = col;
}

lie_deepseek41_device_span after(lie_deepseek41_device_span span, size_t bytes) {
    if (!bytes)
        return span;
    return {static_cast<unsigned char *>(span.data) + bytes, span.bytes - bytes};
}

lie_deepseek41_candidate_rows suffix(lie_deepseek41_candidate_rows r, uint32_t skip) {
    r.start += skip;
    r.rows -= skip;
    return r;
}

bool select_blocks(const lie_deepseek41_index_select_request &r,
    const lie_deepseek41_index_select_buffers &b, const lie_deepseek41_index_select_plan &plan,
    hipStream_t stream) {
    if (plan.sparse_begin == r.rows.rows) {
        if (plan.mask_bytes)
            return hipMemsetAsync(b.block_mask.data, 0, plan.mask_bytes, stream) == hipSuccess;
        return true;
    }
    const auto rows = suffix(r.rows, plan.sparse_begin);
    const auto scores = after(b.scores, plan.sparse_begin * plan.score_row_bytes);
    const auto mask = after(b.block_mask, (size_t)plan.sparse_begin * r.mask_stride * sizeof(float));
    if (!plan.source)
        return lie_hip_deepseek41_candidate_filter(&rows, scores, mask, r.mask_stride, stream);
    const lie_deepseek41_topk_request request = {rows, LIE_DEEPSEEK41_TOPK_BLOCKS, r.mask_stride};
    const size_t ids_bytes = (size_t)rows.rows * LIE_DEEPSEEK41_BLOCK_TOPK * sizeof(uint32_t);
    const lie_deepseek41_topk_buffers buffers = {
        b.block_scores, {b.scratch.data, ids_bytes}, after(b.scratch, ids_bytes), mask
    };
    return lie_hip_deepseek41_candidate_blocks(&rows, scores, b.block_scores, stream) &&
           lie_hip_deepseek41_topk(&request, &buffers, stream);
}
}

extern "C" bool lie_hip_deepseek41_index_select(const lie_deepseek41_index_select_request *r,
    const lie_deepseek41_index_select_buffers *b, void *opaque) {
    lie_deepseek41_index_select_plan plan;
    if (!lie_deepseek41_index_select_bind(r, b, &plan))
        return false;
    const auto stream = static_cast<hipStream_t>(opaque);
    if (!select_blocks(*r, *b, plan, stream))
        return false;
    if (plan.short_rows) {
        auto short_rows = r->rows;
        short_rows.rows = plan.short_rows;
        hipLaunchKernelGGL(select_visible, dim3(plan.short_rows * keep / threads), dim3(threads), 0,
            stream, static_cast<uint32_t *>(b->selected.data), short_rows);
        if (hipGetLastError() != hipSuccess)
            return false;
    }
    if (plan.short_rows == r->rows.rows)
        return true;
    const lie_deepseek41_topk_request request = {
        suffix(r->rows, plan.short_rows), LIE_DEEPSEEK41_TOPK_POSITIONS, 0
    };
    const lie_deepseek41_topk_buffers buffers = {
        after(b->scores, plan.short_rows * plan.score_row_bytes),
        after(b->selected, (size_t)plan.short_rows * keep * sizeof(uint32_t)),
        b->scratch, {}
    };
    return lie_hip_deepseek41_topk(&request, &buffers, stream);
}
