/* SPDX-License-Identifier: MIT */
#ifndef LIE_GPU_SELECTION_H
#define LIE_GPU_SELECTION_H
#include "lie/gpu_launch.h"
#include <stddef.h>
#include "lie/sampling.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Original F32 greedy candidate, independent of model/session/runtime types. */
typedef struct lie_gpu_argmax_candidate {
    float value;
    int32_t index;
} lie_gpu_argmax_candidate;
/* Sorted sparse histories borrowed on device; offsets are inline launch data.
 * At most seven verification rows, matching the donor contract. */
typedef struct lie_gpu_greedy_penalty_rows {
    const lie_sampling_penalty *penalties;
    uint32_t offsets[8];
} lie_gpu_greedy_penalty_rows;
typedef struct lie_gpu_penalty_argmax_candidate {
    double value;
    int32_t index;
} lie_gpu_penalty_argmax_candidate;
enum {
    LIE_GPU_ARGMAX_PARTS = 64,
    LIE_GPU_TOPK_KEEP = 64,
    LIE_GPU_TOPK_TILE = 1024,
    LIE_GPU_TOPK_MAX_PASSES = 8
};
typedef struct {
    lie_gpu_launch_grid partial, finish;
    size_t scratch_bytes;
} lie_gpu_argmax_plan;
typedef struct {
    lie_gpu_launch_grid grid;
    uint32_t size;
    int8_t source;
    uint8_t destination;
    bool scores;
} lie_gpu_topk_step;
typedef struct {
    lie_gpu_topk_step steps[LIE_GPU_TOPK_MAX_PASSES];
    uint32_t count, workspace_ids;
} lie_gpu_topk_plan;
bool lie_gpu_argmax_plan_make(uint32_t rows, uint32_t vocabulary, lie_gpu_argmax_plan *);
bool lie_gpu_penalty_argmax_plan_make(uint32_t rows, uint32_t vocabulary,
                                       lie_gpu_argmax_plan *);
bool lie_gpu_gather_candidates_plan(uint32_t rows, uint32_t vocabulary, lie_gpu_launch_grid *);
bool lie_gpu_topk_plan_make(uint32_t vocabulary, lie_gpu_topk_plan *);
uint32_t lie_gpu_topk_workspace_ids(uint32_t vocabulary);
#ifdef __cplusplus
}
#endif
#endif
