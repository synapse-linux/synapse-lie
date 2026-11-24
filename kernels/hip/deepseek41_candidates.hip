// SPDX-License-Identifier: MIT
// Candidate block scoring and filtering from antirez/ds4 b3f50180, ds4_deepseek41_cuda.cuh.
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
#include "lie/deepseek41_candidates.h"
#include "deepseek41_wave.hpp"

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

namespace {
template<bool masked>
__global__ void index_scores(float *scores, const float *queries, const float *weights,
    const float *keys, const float *mask, lie_deepseek41_candidate_rows r) {
    constexpr uint32_t heads = LIE_DEEPSEEK41_INDEX_HEADS;
    constexpr uint32_t dim = LIE_DEEPSEEK41_INDEX_WIDTH;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row = blockIdx.y;
    const uint32_t key_index = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u;
    if (key_index >= r.width)
        return;
    float *score = scores + (size_t)row * r.width + key_index;
    if (key_index >= (r.start + row + 1u) / r.ratio ||
        (masked && mask[key_index / LIE_DEEPSEEK41_CANDIDATE_BLOCK] != 0.0f)) {
        if (!lane)
            *score = -INFINITY;
        return;
    }
    const float *key = keys + (size_t)key_index * dim + lane;
    const float4 kv = make_float4(key[0], key[32], key[64], key[96]);
    const float *query = queries + (size_t)row * heads * dim + lane;
    const float *weight = weights + (size_t)row * heads;
    float total = 0.0f;
    for (uint32_t head = 0; head < heads; ++head, query += dim) {
        const float a = __fadd_rn(__fmul_rn(query[0], kv.x), __fmul_rn(query[64], kv.z));
        const float b = __fadd_rn(__fmul_rn(query[32], kv.y), __fmul_rn(query[96], kv.w));
        const float dot = lie::deepseek41_hip::wave_sum(__fadd_rn(a, b));
        total += fmaxf(dot, 0.0f) * weight[head];
    }
    if (!lane)
        *score = total * (1.0f / 64.0f);
}
}

extern "C" bool lie_hip_deepseek41_index_scores(const lie_deepseek41_candidate_rows *r,
    const lie_deepseek41_index_score_buffers *b, void *opaque) {
    lie_deepseek41_index_score_plan plan;
    if (!lie_deepseek41_index_score_bind(r, b, &plan))
        return false;
    const auto kernel = plan.mask_bytes ? index_scores<true> : index_scores<false>;
    hipLaunchKernelGGL(kernel, dim3(plan.grid.x, plan.grid.y), dim3(plan.grid.threads), 0,
        static_cast<hipStream_t>(opaque), static_cast<float *>(b->scores.data),
        static_cast<const float *>(b->queries.data), static_cast<const float *>(b->weights.data),
        static_cast<const float *>(b->keys.data), static_cast<const float *>(b->block_mask.data), *r);
    return hipGetLastError() == hipSuccess;
}
