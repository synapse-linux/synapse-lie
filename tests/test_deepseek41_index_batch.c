/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_index_batch.h"
#include <assert.h>

static void test_short_then_sparse(void) {
    lie_deepseek41_index_select_request r = {
        .rows = {540u, 70u, 470u, 1u}, .layer = 20u, .prefill = true
    };
    lie_deepseek41_index_batch_plan plan;
    lie_deepseek41_index_batch_slice slice;
    assert(lie_deepseek41_index_batch_plan_make(&r, &plan));
    assert(plan.ids_per_row == 512u && plan.selected_bytes == 70u * 512u * sizeof(uint32_t));
    assert(plan.query_bytes == 70u * plan.query_row_bytes);
    assert(plan.score_bytes == 32u * 540u * sizeof(float) && !plan.mask_bytes);
    assert(lie_deepseek41_index_batch_slice_make(&r, 0, &slice) && !slice.score);
    assert(lie_deepseek41_index_batch_slice_make(&r, 32, &slice) && slice.score);
    assert(slice.query_offset == 32u * plan.query_row_bytes && slice.request.rows.start == 502u);
    assert(lie_deepseek41_index_batch_slice_make(&r, 64, &slice) && slice.score);
    assert(slice.request.rows.rows == 6u && slice.selected_offset == 64u * 512u * sizeof(uint32_t));
    assert(!lie_deepseek41_index_batch_slice_make(&r, 70, &slice));
    assert(!lie_deepseek41_index_batch_slice_make(&r, 63, &slice));

    r.rows = (lie_deepseek41_candidate_rows){16426u, 66u, 16360u, 1u};
    r.mask_stride = 2060u;
    assert(lie_deepseek41_index_batch_plan_make(&r, &plan));
    assert(plan.score_bytes == 32u * 16426u * sizeof(float));
    assert(plan.block_score_bytes == 32u * 2054u * sizeof(float));
    assert(plan.mask_bytes == (65u * 2060u + 2054u) * sizeof(float));
    assert(lie_deepseek41_index_batch_slice_make(&r, 64, &slice) && slice.score);
    assert(slice.mask_offset == 64u * 2060u * sizeof(float) && slice.request.rows.rows == 2u);
    const size_t source_scratch = plan.scratch_bytes;
    r.layer = 24u;
    assert(lie_deepseek41_index_batch_plan_make(&r, &plan));
    assert(!plan.block_score_bytes && plan.scratch_bytes <= source_scratch);
    r.mask_stride = 2053;
    assert(!lie_deepseek41_index_batch_plan_make(&r, &plan));
}

static void test_singleton_and_context_limit(void) {
    lie_deepseek41_index_select_request r = {
        .rows = {512u, 1u, 1023u, 2u}, .layer = 2u, .prefill = true
    };
    lie_deepseek41_index_batch_plan plan;
    lie_deepseek41_index_batch_slice slice;
    assert(lie_deepseek41_index_batch_plan_make(&r, &plan));
    assert(plan.ids_per_row == 512u && plan.score_bytes == 512u * sizeof(float));
    assert(lie_deepseek41_index_batch_slice_make(&r, 0, &slice));
    assert(slice.score && !slice.request.prefill);
    r = (lie_deepseek41_index_select_request){
        .rows = {33u, 33u, 0u, 1u}, .layer = 20u, .prefill = true
    };
    uint32_t ids[33u * 512u];
    const lie_deepseek41_index_batch_buffers only_ids = {
        .select.selected = {ids, sizeof(ids)}
    };
    assert(lie_deepseek41_index_batch_bind(&r, &only_ids, &plan));
    assert(!plan.score_bytes && !plan.query_bytes && !plan.scratch_bytes);
    assert(lie_deepseek41_index_batch_slice_make(&r, 32, &slice));
    assert(!slice.score && slice.request.prefill && slice.request.rows.rows == 1u);

    r.rows = (lie_deepseek41_candidate_rows){
        LIE_DEEPSEEK41_PHYSICAL_CONTEXT, 65u, LIE_DEEPSEEK41_PHYSICAL_CONTEXT - 65u, 1u
    };
    r.mask_stride = LIE_DEEPSEEK41_PHYSICAL_CONTEXT / LIE_DEEPSEEK41_CANDIDATE_BLOCK;
    assert(lie_deepseek41_index_batch_plan_make(&r, &plan));
    assert(plan.score_bytes == (size_t)32u * LIE_DEEPSEEK41_PHYSICAL_CONTEXT * sizeof(float));
    assert(plan.mask_bytes == (size_t)65u * r.mask_stride * sizeof(float));
    r.rows.start += 1u;
    assert(!lie_deepseek41_index_batch_plan_make(&r, &plan));
}

int main(void) {
    test_short_then_sparse();
    test_singleton_and_context_limit();
    return 0;
}
