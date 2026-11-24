/* SPDX-License-Identifier: MIT */
#include "lie/deepseek41_index_select.h"
#include <assert.h>
#include <math.h>
#include <stdlib.h>

typedef struct { float score; uint32_t id; } entry;

static int best_first(const void *left, const void *right) {
    const entry *a = left, *b = right;
    if (a->score != b->score)
        return a->score > b->score ? -1 : 1;
    return (a->id > b->id) - (a->id < b->id);
}

static void compare_tree_to_full_sort(void) {
    const lie_deepseek41_topk_request r = {
        .rows = {70003u, 2u, 70001u, 1u}, .kind = LIE_DEEPSEEK41_TOPK_POSITIONS
    };
    lie_deepseek41_topk_plan plan;
    assert(lie_deepseek41_topk_plan_make(&r, &plan));
    assert(plan.width == 70003u && plan.count == 3u && plan.selected == 512u);
    float *scores = malloc(plan.score_bytes);
    uint32_t *scratch = malloc(plan.scratch_bytes);
    uint32_t *selected = malloc(plan.selected_bytes);
    entry *reference = malloc((size_t)plan.width * sizeof(*reference));
    assert(scores && scratch && selected && reference);
    const lie_deepseek41_topk_buffers b = {
        .scores = {scores, plan.score_bytes}, .scratch = {scratch, plan.scratch_bytes},
        .selected = {selected, plan.selected_bytes}
    };
    assert(lie_deepseek41_topk_bind(&r, &b, &plan));

    for (uint32_t row = 0; row < r.rows.rows; ++row) {
        for (uint32_t id = 0; id < plan.width; ++id) {
            float score = (float)((id * 1193u + row * 7u) % 17u);
            if (id % 8u < 6u)
                score = -INFINITY;
            if (id == plan.width - 1u)
                score = INFINITY;
            scores[(size_t)row * plan.width + id] = score;
        }
    }
    for (uint32_t i = 0; i < plan.count; ++i) {
        const lie_deepseek41_topk_pass *pass = &plan.pass[i];
        const uint32_t *input = i ? scratch + pass->input_offset : NULL;
        uint32_t *output = i + 1u == plan.count ? selected : scratch + pass->output_offset;
        assert(pass->grid.x == r.rows.rows && pass->grid.y == pass->groups);
        for (uint32_t row = 0; row < r.rows.rows; ++row) {
            const uint32_t visible = r.rows.start + row + 1u;
            for (uint32_t group = 0; group < pass->groups; ++group) {
                entry local[LIE_DEEPSEEK41_TOPK_TILE];
                const uint32_t start = group * pass->tile;
                for (uint32_t j = 0; j < pass->tile; ++j) {
                    uint32_t id = UINT32_MAX;
                    if (start + j < pass->input_width)
                        id = input ? input[(size_t)row * pass->input_width + start + j] : start + j;
                    local[j] = id < visible
                        ? (entry){scores[(size_t)row * plan.width + id], id}
                        : (entry){-INFINITY, UINT32_MAX};
                }
                qsort(local, pass->tile, sizeof(local[0]), best_first);
                for (uint32_t j = 0; j < plan.selected; ++j)
                    output[(size_t)row * pass->output_width + group * plan.selected + j] = local[j].id;
            }
        }
    }
    for (uint32_t row = 0; row < r.rows.rows; ++row) {
        const uint32_t visible = r.rows.start + row + 1u;
        for (uint32_t j = 0; j < visible; ++j)
            reference[j] = (entry){scores[(size_t)row * plan.width + j], j};
        qsort(reference, visible, sizeof(*reference), best_first);
        for (uint32_t j = 0; j < plan.selected; ++j)
            assert(selected[(size_t)row * plan.selected + j] == reference[j].id);
    }

    lie_deepseek41_topk_buffers invalid = b;
    invalid.scratch.bytes -= sizeof(uint32_t);
    assert(!lie_deepseek41_topk_bind(&r, &invalid, &plan));
    invalid.scratch = b.scores;
    assert(!lie_deepseek41_topk_bind(&r, &invalid, &plan));
    free(reference);
    free(selected);
    free(scratch);
    free(scores);
}

static void test_index_selection(void) {
    lie_deepseek41_index_select_request r = {
        .rows = {514u, 4u, 510u, 1u}, .layer = 20u, .prefill = true
    };
    lie_deepseek41_index_select_plan plan;
    assert(lie_deepseek41_index_select_plan_make(&r, &plan));
    assert(plan.short_rows == 2u && plan.sparse_begin == 4u && plan.source);
    assert(plan.ids_per_row == 512u && plan.mask_bytes == 0u && plan.scratch_bytes == 0u);
    assert(plan.selected_bytes == 4u * 512u * sizeof(uint32_t));
    assert(plan.score_bytes == 4u * 514u * sizeof(float));

    r.rows = (lie_deepseek41_candidate_rows){100u, 4u, 96u, 1u};
    uint32_t ids[4u * 512u];
    const lie_deepseek41_index_select_buffers only_ids = { .selected = {ids, sizeof(ids)} };
    assert(lie_deepseek41_index_select_bind(&r, &only_ids, &plan));
    assert(plan.short_rows == 4u && plan.score_bytes == 0u);

    r.rows = (lie_deepseek41_candidate_rows){16386u, 4u, 16382u, 1u};
    r.mask_stride = 2052u;
    assert(lie_deepseek41_index_select_plan_make(&r, &plan));
    assert(!plan.short_rows && plan.sparse_begin == 2u && plan.source);
    assert(plan.block_score_bytes == 2u * 2049u * sizeof(float));
    assert(plan.mask_bytes == (3u * 2052u + 2049u) * sizeof(float));
    const size_t source_scratch = plan.scratch_bytes;
    r.layer = 21u;
    assert(lie_deepseek41_index_select_plan_make(&r, &plan));
    assert(plan.sparse_begin == 2u && !plan.source && !plan.block_score_bytes);
    assert(plan.scratch_bytes > 0u && plan.scratch_bytes <= source_scratch);

    r = (lie_deepseek41_index_select_request){
        .rows = {51u, 1u, 50u, 1u}, .layer = 20u, .mask_stride = 8u, .prefill = false
    };
    assert(lie_deepseek41_index_select_plan_make(&r, &plan));
    assert(!plan.short_rows && plan.ids_per_row == 51u && plan.sparse_begin == 1u);
    assert(plan.mask_bytes == 7u * sizeof(float) && plan.block_score_bytes == 0u);
    r.mask_stride = 6u;
    assert(!lie_deepseek41_index_select_plan_make(&r, &plan));
    assert(plan.mask_bytes == 7u * sizeof(float));
}

int main(void) {
    lie_deepseek41_topk_request r = {
        .rows = {1025u, 1u, 1024u, 1u}, .kind = LIE_DEEPSEEK41_TOPK_POSITIONS
    };
    lie_deepseek41_topk_plan plan;
    assert(lie_deepseek41_topk_plan_make(&r, &plan));
    assert(plan.count == 1u && plan.scratch_bytes == 0u && plan.pass[0].tile == 2048u);
    r.rows = (lie_deepseek41_candidate_rows){513u, 2u, 511u, 1u};
    assert(lie_deepseek41_topk_plan_make(&r, &plan) && plan.selected == 512u);
    r.rows.start = 510u;
    assert(!lie_deepseek41_topk_plan_make(&r, &plan));
    assert(plan.selected == 512u);

    r = (lie_deepseek41_topk_request){
        .rows = {131080u, 2u, 131070u, 1u},
        .kind = LIE_DEEPSEEK41_TOPK_BLOCKS, .mask_stride = 16390u
    };
    assert(lie_deepseek41_topk_plan_make(&r, &plan));
    assert(plan.selected == 2048u && plan.width == 16385u && plan.count == 3u);
    assert(plan.mask_bytes == (16390u + 16385u) * sizeof(float));
    r.rows.start = 131072u;
    assert(lie_deepseek41_topk_plan_make(&r, &plan));
    assert(plan.pass[0].groups == 5u && plan.count == 4u);
    r.mask_stride = 16384u;
    assert(!lie_deepseek41_topk_plan_make(&r, &plan));
    r.mask_stride = 0u;
    r.rows = (lie_deepseek41_candidate_rows){
        LIE_DEEPSEEK41_PHYSICAL_CONTEXT, 1u, LIE_DEEPSEEK41_PHYSICAL_CONTEXT - 1u, 1u
    };
    assert(lie_deepseek41_topk_plan_make(&r, &plan));
    assert(plan.width == 131072u && plan.selected == 2048u && plan.count == 6u);
    compare_tree_to_full_sort();
    test_index_selection();
    return 0;
}
