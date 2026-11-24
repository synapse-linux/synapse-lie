/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_topk.h"
#include "deepseek41_device_internal.h"

static uint32_t score_width(uint32_t positions, uint32_t group) {
    return (positions + group - 1u) / group;
}

static uint32_t sort_tile(uint32_t width) {
    uint32_t tile = 512u;
    while (tile < width)
        tile *= 2u;
    return tile;
}

bool lie_deepseek41_topk_plan_make(const lie_deepseek41_topk_request *r,
                                   lie_deepseek41_topk_plan *out) {
    if (!r || !out)
        return false;
    lie_deepseek41_candidate_plan candidates;
    if (!lie_deepseek41_candidate_plan_make(
            &r->rows, LIE_DEEPSEEK41_CANDIDATE_BLOCK_SCORES, 0, &candidates))
        return false;
    uint32_t group, limit;
    switch (r->kind) {
    case LIE_DEEPSEEK41_TOPK_POSITIONS:
        if (r->mask_stride)
            return false;
        group = 1u;
        limit = LIE_DEEPSEEK41_POSITION_TOPK;
        break;
    case LIE_DEEPSEEK41_TOPK_BLOCKS:
        if (r->mask_stride && r->mask_stride < candidates.blocks)
            return false;
        group = LIE_DEEPSEEK41_CANDIDATE_BLOCK;
        limit = LIE_DEEPSEEK41_BLOCK_TOPK;
        break;
    default:
        return false;
    }
    const uint32_t first = (r->rows.start + 1u) / r->rows.ratio;
    const uint32_t last = (r->rows.start + r->rows.rows) / r->rows.ratio;
    if (!first || last > r->rows.width)
        return false;
    const uint32_t usable = score_width(last, group);
    const uint32_t selected = usable < limit ? usable : limit;
    if (score_width(first, group) < selected)
        return false;

    lie_deepseek41_topk_plan plan = {
        .width = score_width(r->rows.width, group), .selected = selected
    };
    const uint64_t scores = (uint64_t)plan.width * r->rows.rows;
    const uint64_t selections = (uint64_t)selected * r->rows.rows;
    const uint64_t mask = r->mask_stride
        ? (uint64_t)(r->rows.rows - 1u) * r->mask_stride + plan.width : 0;
    if (scores > SIZE_MAX / sizeof(float) || selections > SIZE_MAX / sizeof(uint32_t) ||
        mask > SIZE_MAX / sizeof(float))
        return false;
    plan.score_bytes = (size_t)scores * sizeof(float);
    plan.selected_bytes = (size_t)selections * sizeof(uint32_t);
    plan.mask_bytes = (size_t)mask * sizeof(float);

    uint64_t scratch = 0;
    uint32_t width = usable;
    size_t previous_offset = 0;
    for (;;) {
        const uint32_t groups = (width + LIE_DEEPSEEK41_TOPK_TILE - 1u) / LIE_DEEPSEEK41_TOPK_TILE;
        const uint32_t output_width = groups * selected;
        const uint32_t tile = groups == 1u ? sort_tile(width) : LIE_DEEPSEEK41_TOPK_TILE;
        if (plan.count == LIE_DEEPSEEK41_TOPK_MAX_PASSES || scratch > SIZE_MAX / sizeof(uint32_t))
            return false;
        lie_deepseek41_topk_pass *pass = &plan.pass[plan.count++];
        *pass = (lie_deepseek41_topk_pass){
            .input_width = width, .output_width = output_width, .groups = groups, .tile = tile,
            .input_offset = previous_offset, .output_offset = (size_t)scratch,
            .grid = {r->rows.rows, groups, 1u, tile < 1024u ? tile : 1024u}
        };
        if (groups == 1u)
            break;
        previous_offset = (size_t)scratch;
        scratch += (uint64_t)output_width * r->rows.rows;
        width = output_width;
    }
    plan.scratch_bytes = (size_t)scratch * sizeof(uint32_t);
    *out = plan;
    return true;
}

bool lie_deepseek41_topk_bind(const lie_deepseek41_topk_request *r,
    const lie_deepseek41_topk_buffers *b, lie_deepseek41_topk_plan *out) {
    lie_deepseek41_topk_plan plan;
    if (!b || !out || !lie_deepseek41_topk_plan_make(r, &plan))
        return false;
    const lie_deepseek41_device_span spans[] = {b->scores, b->selected, b->scratch, b->mask};
    const size_t need[] = {plan.score_bytes, plan.selected_bytes, plan.scratch_bytes, plan.mask_bytes};
    const size_t alignment[] = {
        _Alignof(float), _Alignof(uint32_t), _Alignof(uint32_t), _Alignof(float)
    };
    if (!lie_deepseek41_spans_valid(spans, need, alignment, 4))
        return false;
    *out = plan;
    return true;
}
