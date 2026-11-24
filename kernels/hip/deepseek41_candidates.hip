// SPDX-License-Identifier: MIT
// Candidate block scoring and filtering from antirez/ds4 b3f50180, ds4_deepseek41_cuda.cuh.
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
#include "lie/deepseek41_candidates.h"
#include <hip/hip_runtime.h>

namespace {
template<bool filter>
__global__ void candidates(float *out, const float *scores, const float *mask,
    lie_deepseek41_candidate_rows r, uint32_t output_width, uint32_t mask_stride) {
    constexpr uint32_t group = LIE_DEEPSEEK41_CANDIDATE_BLOCK;
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)output_width * r.rows)
        return;
    const uint32_t row = i / output_width, col = i % output_width;
    const uint32_t visible = min(r.width, (r.start + row + 1u) / r.ratio);
    if constexpr (filter) {
        out[i] = col < visible && mask[(size_t)row * mask_stride + col / group] == 0.0f
            ? scores[i] : -INFINITY;
    } else {
        float best = -INFINITY;
        const uint32_t end = min(visible, (col + 1u) * group);
        for (uint32_t slot = col * group; slot < end; ++slot)
            best = fmaxf(best, scores[(size_t)row * r.width + slot]);
        // Keep the newest partially visible or full block in the candidate set.
        out[i] = visible && col == (visible - 1u) / group ? INFINITY : best;
    }
}
}

extern "C" bool lie_hip_deepseek41_candidate_blocks(const lie_deepseek41_candidate_rows *r,
    lie_deepseek41_device_span scores, lie_deepseek41_device_span block_scores, void *opaque) {
    lie_deepseek41_candidate_plan plan;
    if (!lie_deepseek41_candidate_bind(r, LIE_DEEPSEEK41_CANDIDATE_BLOCK_SCORES,
                                      scores, block_scores, 0, &plan))
        return false;
    hipLaunchKernelGGL(candidates<false>, dim3(plan.grid.x), dim3(plan.grid.threads), 0,
        static_cast<hipStream_t>(opaque), static_cast<float *>(block_scores.data),
        static_cast<const float *>(scores.data), nullptr, *r, plan.blocks, 0);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool lie_hip_deepseek41_candidate_filter(const lie_deepseek41_candidate_rows *r,
    lie_deepseek41_device_span scores, lie_deepseek41_device_span mask,
    uint32_t mask_stride, void *opaque) {
    lie_deepseek41_candidate_plan plan;
    if (!lie_deepseek41_candidate_bind(r, LIE_DEEPSEEK41_CANDIDATE_FILTER,
                                      scores, mask, mask_stride, &plan))
        return false;
    hipLaunchKernelGGL(candidates<true>, dim3(plan.grid.x), dim3(plan.grid.threads), 0,
        static_cast<hipStream_t>(opaque), static_cast<float *>(scores.data),
        static_cast<const float *>(scores.data), static_cast<const float *>(mask.data),
        *r, r->width, plan.mask_stride);
    return hipGetLastError() == hipSuccess;
}
