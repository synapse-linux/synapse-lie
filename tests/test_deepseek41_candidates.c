/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_candidates.h"
#include <assert.h>

static void test_index_scores(void) {
    float scores[34], queries[2 * 32 * 128], weights[64], keys[17 * 128], mask[3];
    lie_deepseek41_index_score_buffers b = {
        .scores = {scores, sizeof(scores)}, .queries = {queries, sizeof(queries)},
        .weights = {weights, sizeof(weights)}, .keys = {keys, sizeof(keys)}
    };
    lie_deepseek41_candidate_rows rows = {17u, 2u, 15u, 1u};
    lie_deepseek41_index_score_plan plan;
    assert(lie_deepseek41_index_score_bind(&rows, &b, &plan));
    assert(plan.grid.x == 3u && plan.grid.y == 2u && plan.grid.threads == 256u);
    assert(plan.key_bytes == sizeof(keys) && plan.query_bytes == sizeof(queries));
    assert(plan.score_bytes == sizeof(scores) && plan.weight_bytes == sizeof(weights));
    assert(plan.mask_bytes == 0u);

    b.block_mask = (lie_deepseek41_device_span){mask, sizeof(mask)};
    assert(!lie_deepseek41_index_score_bind(&rows, &b, &plan));
    assert(plan.grid.y == 2u && plan.mask_bytes == 0u);
    rows.rows = 1u;
    assert(lie_deepseek41_index_score_bind(&rows, &b, &plan));
    assert(plan.grid.y == 1u && plan.mask_bytes == sizeof(mask));
    b.block_mask.bytes -= sizeof(float);
    assert(!lie_deepseek41_index_score_bind(&rows, &b, &plan));
    b.block_mask = (lie_deepseek41_device_span){0};
    rows.start = 17u;
    assert(!lie_deepseek41_index_score_bind(&rows, &b, &plan));
}

int main(void) {
    const lie_deepseek41_candidate_rows rows = {17u, 3u, 15u, 1u};
    lie_deepseek41_candidate_plan plan;
    assert(lie_deepseek41_candidate_plan_make(
        &rows, LIE_DEEPSEEK41_CANDIDATE_BLOCK_SCORES, 0, &plan));
    assert(plan.blocks == 3u && plan.mask_stride == 0u && plan.mask_bytes == 0u);
    assert(plan.score_bytes == 51u * sizeof(float) && plan.output_bytes == 9u * sizeof(float));
    assert(plan.grid.x == 1u && plan.grid.threads == 256u);

    float scores[51], block_scores[9], mask[19];
    const lie_deepseek41_device_span score_span = {scores, sizeof(scores)};
    const lie_deepseek41_device_span blocks_span = {block_scores, sizeof(block_scores)};
    const lie_deepseek41_device_span mask_span = {mask, sizeof(mask)};
    assert(lie_deepseek41_candidate_bind(
        &rows, LIE_DEEPSEEK41_CANDIDATE_BLOCK_SCORES, score_span, blocks_span, 0, &plan));
    assert(lie_deepseek41_candidate_bind(
        &rows, LIE_DEEPSEEK41_CANDIDATE_FILTER, score_span, mask_span, 8, &plan));
    assert(plan.mask_stride == 8u && plan.mask_bytes == sizeof(mask));
    assert(plan.score_bytes == sizeof(scores) && plan.output_bytes == sizeof(scores));
    assert(!lie_deepseek41_candidate_bind(
        &rows, LIE_DEEPSEEK41_CANDIDATE_FILTER, score_span, mask_span, 9, &plan));
    assert(plan.mask_stride == 8u && plan.mask_bytes == sizeof(mask));
    assert(!lie_deepseek41_candidate_bind(
        &rows, LIE_DEEPSEEK41_CANDIDATE_FILTER, score_span, score_span, 0, &plan));
    assert(!lie_deepseek41_candidate_plan_make(
        &rows, LIE_DEEPSEEK41_CANDIDATE_FILTER, 2, &plan));
    assert(lie_deepseek41_candidate_plan_make(
        &rows, LIE_DEEPSEEK41_CANDIDATE_FILTER, 0, &plan));
    assert(plan.mask_stride == 3u && plan.mask_bytes == 9u * sizeof(float));

    const lie_deepseek41_candidate_rows last = {
        LIE_DEEPSEEK41_PHYSICAL_CONTEXT / 2u, 1u, LIE_DEEPSEEK41_PHYSICAL_CONTEXT - 1u, 2u
    };
    assert(lie_deepseek41_candidate_plan_make(
        &last, LIE_DEEPSEEK41_CANDIDATE_BLOCK_SCORES, 0, &plan));
    assert(plan.blocks == 65536u && plan.grid.x == 256u);
    lie_deepseek41_candidate_rows invalid = last;
    invalid.rows = 2u;
    assert(!lie_deepseek41_candidate_plan_make(
        &invalid, LIE_DEEPSEEK41_CANDIDATE_BLOCK_SCORES, 0, &plan));
    assert(plan.blocks == 65536u && plan.grid.x == 256u);
    test_index_scores();
    return 0;
}
