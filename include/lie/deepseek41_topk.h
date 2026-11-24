/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_TOPK_H
#define LIE_DEEPSEEK41_TOPK_H
#include "lie/deepseek41_candidates.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_DEEPSEEK41_TOPK_TILE 4096u
#define LIE_DEEPSEEK41_TOPK_MAX_PASSES 9u

typedef enum {
    LIE_DEEPSEEK41_TOPK_POSITIONS,
    LIE_DEEPSEEK41_TOPK_BLOCKS
} lie_deepseek41_topk_kind;

typedef struct {
    lie_deepseek41_candidate_rows rows;
    lie_deepseek41_topk_kind kind;
    /* Zero omits the block mask. Nonzero specifies the mask row stride. */
    uint32_t mask_stride;
} lie_deepseek41_topk_request;

typedef struct {
    uint32_t input_width, output_width, groups, tile;
    size_t input_offset, output_offset;
    lie_gpu_launch_grid grid;
} lie_deepseek41_topk_pass;

typedef struct {
    uint32_t width, selected, count;
    size_t score_bytes, selected_bytes, scratch_bytes, mask_bytes;
    lie_deepseek41_topk_pass pass[LIE_DEEPSEEK41_TOPK_MAX_PASSES];
} lie_deepseek41_topk_plan;

typedef struct {
    lie_deepseek41_device_span scores, selected, scratch, mask;
} lie_deepseek41_topk_buffers;

/* Input scores use the row stride reported in plan.width. A batch must
 * have a common selected count across rows. Break at the 512-position or
 * 2048-block threshold if the batch straddles it. Equal scores prefer the
 * lower index. Rows in the optional block mask use 0 for a selected block
 * and negative infinity otherwise. Mask padding is left untouched.
 * scratch offsets are in uint32_t elements. */
bool lie_deepseek41_topk_plan_make(const lie_deepseek41_topk_request *,
                                   lie_deepseek41_topk_plan *out);
bool lie_deepseek41_topk_bind(const lie_deepseek41_topk_request *,
    const lie_deepseek41_topk_buffers *, lie_deepseek41_topk_plan *out);

/* Caller owns scratch through stream completion. Any failed enqueue after
 * an earlier launch requires stream retirement before sharing the buffers. */
bool lie_hip_deepseek41_topk(const lie_deepseek41_topk_request *,
    const lie_deepseek41_topk_buffers *, void *stream);
#ifdef __cplusplus
}
#endif
#endif
