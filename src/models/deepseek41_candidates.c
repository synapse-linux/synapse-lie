/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_candidates.h"
#include "deepseek41_device_internal.h"

bool lie_deepseek41_candidate_plan_make(const lie_deepseek41_candidate_rows *r,
    lie_deepseek41_candidate_operation operation, uint32_t mask_stride,
    lie_deepseek41_candidate_plan *out) {
    const uint32_t threads = 256u;
    if (!r || !out || !r->width || !r->rows || (r->ratio != 1u && r->ratio != 2u) ||
        r->start >= LIE_DEEPSEEK41_PHYSICAL_CONTEXT ||
        r->rows > LIE_DEEPSEEK41_PHYSICAL_CONTEXT - r->start ||
        r->width > LIE_DEEPSEEK41_PHYSICAL_CONTEXT / r->ratio)
        return false;
    const uint32_t blocks = (r->width + LIE_DEEPSEEK41_CANDIDATE_BLOCK - 1u) /
                            LIE_DEEPSEEK41_CANDIDATE_BLOCK;
    uint64_t outputs, mask = 0;
    switch (operation) {
    case LIE_DEEPSEEK41_CANDIDATE_BLOCK_SCORES:
        if (mask_stride)
            return false;
        outputs = (uint64_t)blocks * r->rows;
        break;
    case LIE_DEEPSEEK41_CANDIDATE_FILTER:
        if (!mask_stride)
            mask_stride = blocks;
        if (mask_stride < blocks)
            return false;
        outputs = (uint64_t)r->width * r->rows;
        mask = (uint64_t)mask_stride * (r->rows - 1u) + blocks;
        break;
    default:
        return false;
    }
    const uint64_t scores = (uint64_t)r->width * r->rows;
    const uint64_t groups = (outputs + threads - 1u) / threads;
    if (scores > SIZE_MAX / sizeof(float) || mask > SIZE_MAX / sizeof(float) ||
        groups > INT32_MAX)
        return false;
    *out = (lie_deepseek41_candidate_plan){
        .blocks = blocks, .mask_stride = mask_stride,
        .score_bytes = (size_t)scores * sizeof(float),
        .output_bytes = (size_t)outputs * sizeof(float),
        .mask_bytes = (size_t)mask * sizeof(float),
        .grid = {(uint32_t)groups, 1u, 1u, threads}
    };
    return true;
}

bool lie_deepseek41_candidate_bind(const lie_deepseek41_candidate_rows *r,
    lie_deepseek41_candidate_operation operation, lie_deepseek41_device_span scores,
    lie_deepseek41_device_span output_or_mask, uint32_t mask_stride,
    lie_deepseek41_candidate_plan *out) {
    lie_deepseek41_candidate_plan plan;
    if (!out || !lie_deepseek41_candidate_plan_make(r, operation, mask_stride, &plan))
        return false;
    const lie_deepseek41_device_span spans[] = {scores, output_or_mask};
    const size_t bytes[] = {plan.score_bytes, plan.mask_bytes ? plan.mask_bytes : plan.output_bytes};
    const size_t alignment[] = {_Alignof(float), _Alignof(float)};
    if (!lie_deepseek41_spans_valid(spans, bytes, alignment, 2))
        return false;
    *out = plan;
    return true;
}

bool lie_deepseek41_index_score_plan_make(const lie_deepseek41_candidate_rows *r,
    bool masked, lie_deepseek41_index_score_plan *out) {
    lie_deepseek41_candidate_plan common;
    if (!out || !lie_deepseek41_candidate_plan_make(
            r, LIE_DEEPSEEK41_CANDIDATE_BLOCK_SCORES, 0, &common) ||
        r->rows > 65535u || (r->start + r->rows) / r->ratio > r->width ||
        (masked && r->rows != 1u))
        return false;
    const size_t head_bytes = LIE_DEEPSEEK41_INDEX_WIDTH * sizeof(float);
    const size_t queries = (size_t)r->rows * LIE_DEEPSEEK41_INDEX_HEADS;
    if (queries > SIZE_MAX / head_bytes || r->width > SIZE_MAX / head_bytes)
        return false;
    *out = (lie_deepseek41_index_score_plan){
        .score_bytes = common.score_bytes,
        .query_bytes = queries * head_bytes,
        .weight_bytes = queries * sizeof(float),
        .key_bytes = (size_t)r->width * head_bytes,
        .mask_bytes = masked ? (size_t)common.blocks * sizeof(float) : 0,
        .grid = {common.blocks, r->rows, 1u, 256u}
    };
    return true;
}

bool lie_deepseek41_index_score_bind(const lie_deepseek41_candidate_rows *r,
    const lie_deepseek41_index_score_buffers *b, lie_deepseek41_index_score_plan *out) {
    lie_deepseek41_index_score_plan plan;
    if (!b || !out || !lie_deepseek41_index_score_plan_make(r, b->block_mask.data != NULL, &plan))
        return false;
    const lie_deepseek41_device_span spans[] = {
        b->scores, b->queries, b->weights, b->keys, b->block_mask
    };
    const size_t need[] = {
        plan.score_bytes, plan.query_bytes, plan.weight_bytes, plan.key_bytes, plan.mask_bytes
    };
    const size_t alignment[] = {
        _Alignof(float), _Alignof(float), _Alignof(float), _Alignof(float), _Alignof(float)
    };
    if (!lie_deepseek41_spans_valid(spans, need, alignment, 5))
        return false;
    *out = plan;
    return true;
}
