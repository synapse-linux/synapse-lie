/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_INDEX_SELECT_H
#define LIE_DEEPSEEK41_INDEX_SELECT_H
#include "lie/deepseek41_topk.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    lie_deepseek41_candidate_rows rows;
    uint32_t layer, mask_stride;
    bool prefill;
} lie_deepseek41_index_select_request;

typedef struct {
    lie_deepseek41_device_span scores, selected, block_scores, block_mask, scratch;
} lie_deepseek41_index_select_buffers;

typedef struct {
    uint32_t short_rows, sparse_begin, ids_per_row;
    bool source;
    size_t score_row_bytes;
    size_t score_bytes, selected_bytes, block_score_bytes, mask_bytes, scratch_bytes;
} lie_deepseek41_index_select_plan;

/* Consume the causal scores of one index batch. Layer 20 produces the
 * block mask for subsequent layers. Those layers use the sparse suffix
 * of the same batch mask, and edit their own scores in place.
 * Prefill uses 512 IDs per row and leaves the unused short-row tail
 * untouched. Decode writes min(512, visible) IDs in score order. */
bool lie_deepseek41_index_select_plan_make(const lie_deepseek41_index_select_request *,
    lie_deepseek41_index_select_plan *out);
bool lie_deepseek41_index_select_bind(const lie_deepseek41_index_select_request *,
    const lie_deepseek41_index_select_buffers *, lie_deepseek41_index_select_plan *out);
bool lie_hip_deepseek41_index_select(const lie_deepseek41_index_select_request *,
    const lie_deepseek41_index_select_buffers *, void *stream);
#ifdef __cplusplus
}
#endif
#endif
