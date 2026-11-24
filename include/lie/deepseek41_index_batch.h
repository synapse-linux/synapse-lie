/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_INDEX_BATCH_H
#define LIE_DEEPSEEK41_INDEX_BATCH_H
#include "lie/deepseek41_index_select.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    lie_deepseek41_device_span queries, weights, keys;
    lie_deepseek41_index_select_buffers select;
} lie_deepseek41_index_batch_buffers;

typedef struct {
    size_t query_bytes, weight_bytes, key_bytes, query_row_bytes, weight_row_bytes;
    size_t selected_bytes, mask_bytes, score_bytes, block_score_bytes, scratch_bytes;
    uint32_t ids_per_row;
} lie_deepseek41_index_batch_plan;

typedef struct {
    lie_deepseek41_index_select_request request;
    size_t query_offset, weight_offset, selected_offset, mask_offset;
    bool score;
} lie_deepseek41_index_batch_slice;

/* The layer supplies F32 projected queries and weights at the model's
 * BF16-rounded boundary. The stage rotates and rounds query values in
 * place only on the slices that need scores. The owner supplies the F32
 * expanded FP4 index keys. Selected IDs and block-mask rows span the
 * entire batch. Scores and sort scratch are reused for each 32-row slice. */
bool lie_deepseek41_index_batch_plan_make(const lie_deepseek41_index_select_request *,
    lie_deepseek41_index_batch_plan *out);
bool lie_deepseek41_index_batch_slice_make(const lie_deepseek41_index_select_request *,
    uint32_t row, lie_deepseek41_index_batch_slice *out);
bool lie_deepseek41_index_batch_bind(const lie_deepseek41_index_select_request *,
    const lie_deepseek41_index_batch_buffers *, lie_deepseek41_index_batch_plan *out);

/* The caller owns these spans until device completion. Retire the
 * enclosing forward pass if enqueue fails after any work was submitted. */
bool lie_hip_deepseek41_index_batch(const lie_deepseek41_index_select_request *,
    const lie_deepseek41_index_batch_buffers *, void *stream);
#ifdef __cplusplus
}
#endif
#endif
