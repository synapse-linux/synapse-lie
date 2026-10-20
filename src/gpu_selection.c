/* SPDX-License-Identifier: MIT */
#include "lie/gpu_selection.h"
#include <limits.h>
bool lie_gpu_argmax_plan_make(uint32_t rows, uint32_t vocab, lie_gpu_argmax_plan *out) {
    if (!out || !rows || !vocab || vocab > INT32_MAX || rows > UINT32_MAX / LIE_GPU_ARGMAX_PARTS ||
        SIZE_MAX / (size_t)rows / sizeof(float) < vocab ||
        SIZE_MAX / (size_t)rows / LIE_GPU_ARGMAX_PARTS < sizeof(lie_gpu_argmax_candidate))
        return false;
    lie_gpu_argmax_plan p = {{LIE_GPU_ARGMAX_PARTS, rows, 1, 256},
                             {rows, 1, 1, 256},
                             (size_t)rows * LIE_GPU_ARGMAX_PARTS *
                                 sizeof(lie_gpu_argmax_candidate)};
    *out = p;
    return true;
}
bool lie_gpu_penalty_argmax_plan_make(uint32_t rows, uint32_t vocab,
                                       lie_gpu_argmax_plan *out) {
    lie_gpu_argmax_plan p;
    if (!out || rows > 7 || !lie_gpu_argmax_plan_make(rows, vocab, &p) ||
        SIZE_MAX / (size_t)rows / LIE_GPU_ARGMAX_PARTS <
            sizeof(lie_gpu_penalty_argmax_candidate))
        return false;
    p.scratch_bytes = (size_t)rows * LIE_GPU_ARGMAX_PARTS *
                      sizeof(lie_gpu_penalty_argmax_candidate);
    *out = p;
    return true;
}
bool lie_gpu_gather_candidates_plan(uint32_t rows, uint32_t vocab, lie_gpu_launch_grid *out) {
    if (!out || !rows || !vocab || vocab > INT32_MAX || rows > UINT32_MAX - 255 ||
        SIZE_MAX / (size_t)rows / sizeof(float) < vocab)
        return false;
    *out = (lie_gpu_launch_grid){(rows + 255) / 256, 1, 1, 256};
    return true;
}
uint32_t lie_gpu_topk_workspace_ids(uint32_t vocab) {
    if (!vocab || vocab > INT32_MAX)
        return 0;
    uint32_t tiles = 1 + (vocab - 1) / LIE_GPU_TOPK_TILE;
    return (tiles > 2 ? tiles : 2) * LIE_GPU_TOPK_KEEP;
}
bool lie_gpu_topk_plan_make(uint32_t vocab, lie_gpu_topk_plan *out) {
    if (!out || !vocab || vocab > INT32_MAX)
        return false;
    lie_gpu_topk_plan p = {0};
    p.workspace_ids = lie_gpu_topk_workspace_ids(vocab);
    uint32_t passes = 1, size = vocab;
    while (size > LIE_GPU_TOPK_TILE) {
        ++passes;
        size = (1 + (size - 1) / LIE_GPU_TOPK_TILE) * LIE_GPU_TOPK_KEEP;
    }
    if (passes > LIE_GPU_TOPK_MAX_PASSES)
        return false;
    uint8_t dst = passes % 2 ? 0 : 1;
    int8_t src = -1;
    size = vocab;
    for (uint32_t i = 0; i < passes; ++i) {
        uint32_t blocks = 1 + (size - 1) / LIE_GPU_TOPK_TILE;
        p.steps[i] = (lie_gpu_topk_step){{blocks, 1, 1, 256}, size, src, dst, blocks == 1};
        if (blocks == 1)
            break;
        size = blocks * LIE_GPU_TOPK_KEEP;
        src = (int8_t)dst;
        dst = 1 - dst;
    }
    p.count = passes;
    *out = p;
    return true;
}
