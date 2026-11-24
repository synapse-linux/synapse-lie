/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_CANDIDATES_H
#define LIE_DEEPSEEK41_CANDIDATES_H
#include "lie/deepseek41_device.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    uint32_t width, rows, start, ratio;
} lie_deepseek41_candidate_rows;

typedef enum {
    LIE_DEEPSEEK41_CANDIDATE_BLOCK_SCORES,
    LIE_DEEPSEEK41_CANDIDATE_FILTER
} lie_deepseek41_candidate_operation;

typedef struct {
    uint32_t blocks, mask_stride;
    size_t score_bytes, output_bytes, mask_bytes;
    lie_gpu_launch_grid grid;
} lie_deepseek41_candidate_plan;

/* BLOCK_SCORES produces one score per group of eight compressed positions.
 * FILTER edits the scores in place using the selected block mask from the
 * source layer. For FILTER, a zero mask_stride selects a packed mask. */
bool lie_deepseek41_candidate_plan_make(const lie_deepseek41_candidate_rows *,
    lie_deepseek41_candidate_operation, uint32_t mask_stride,
    lie_deepseek41_candidate_plan *out);
bool lie_deepseek41_candidate_bind(const lie_deepseek41_candidate_rows *,
    lie_deepseek41_candidate_operation, lie_deepseek41_device_span scores,
    lie_deepseek41_device_span output_or_mask, uint32_t mask_stride,
    lie_deepseek41_candidate_plan *out);

bool lie_hip_deepseek41_candidate_blocks(const lie_deepseek41_candidate_rows *,
    lie_deepseek41_device_span scores, lie_deepseek41_device_span block_scores, void *stream);
bool lie_hip_deepseek41_candidate_filter(const lie_deepseek41_candidate_rows *,
    lie_deepseek41_device_span scores, lie_deepseek41_device_span mask,
    uint32_t mask_stride, void *stream);
typedef struct {
    lie_deepseek41_device_span scores, queries, weights, keys, block_mask;
} lie_deepseek41_index_score_buffers;

typedef struct {
    size_t score_bytes, query_bytes, weight_bytes, key_bytes, mask_bytes;
    lie_gpu_launch_grid grid;
} lie_deepseek41_index_score_plan;

/* The unmasked batch has 32 F32 queries of 128 elements per token, and
 * one F32 weight per query. A block mask is supported for a single row.
 * Queries and keys retain the range of the upstream FP4/E8M0 expansion. */
bool lie_deepseek41_index_score_plan_make(const lie_deepseek41_candidate_rows *,
    bool masked, lie_deepseek41_index_score_plan *out);
bool lie_deepseek41_index_score_bind(const lie_deepseek41_candidate_rows *,
    const lie_deepseek41_index_score_buffers *, lie_deepseek41_index_score_plan *out);
bool lie_hip_deepseek41_index_scores(const lie_deepseek41_candidate_rows *,
    const lie_deepseek41_index_score_buffers *, void *stream);

#ifdef __cplusplus
}
#endif
#endif
