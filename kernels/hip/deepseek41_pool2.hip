// SPDX-License-Identifier: MIT
// Pair pooling and carry semantics from antirez/ds4 b3f50180, ds4_deepseek41_cuda.cuh.
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
#include "lie/deepseek41_pool2.h"
#include "deepseek41_bf16.hpp"

namespace {
__global__ void pool_pairs(float *output, const float *kv, const float *scores,
    const float *previous_kv, const float *previous_scores, uint32_t width,
    uint32_t pairs, bool has_previous) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)width * pairs)
        return;
    const size_t col = i % width;
    const int64_t row = 2 * (int64_t)(i / width) - has_previous;
    const size_t right = (size_t)(row + 1) * width + col;
    const float left_kv = row < 0 ? previous_kv[col] : kv[(size_t)row * width + col];
    const float left_score = row < 0 ? previous_scores[col] : scores[(size_t)row * width + col];
    const float right_score = scores[right];
    const float peak = fmaxf(left_score, right_score);
    const float a = expf(left_score - peak), b = expf(right_score - peak);
    output[i] = lie::deepseek41_hip::bf16(__fdiv_rn(
        __fadd_rn(__fmul_rn(left_kv, a), __fmul_rn(kv[right], b)), a + b));
}

__global__ void store_carry(float *previous_kv, float *previous_scores, const float *kv,
                           const float *scores, uint32_t width) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < width) {
        previous_kv[i] = kv[i];
        previous_scores[i] = scores[i];
    }
}
}

extern "C" bool lie_hip_deepseek41_pool2(const lie_deepseek41_pool2_request *r,
    const lie_deepseek41_pool2_buffers *b, void *opaque) {
    lie_deepseek41_pool2_plan plan;
    if (!lie_deepseek41_pool2_bind(r, b, &plan))
        return false;
    const auto stream = static_cast<hipStream_t>(opaque);
    const auto *kv = static_cast<const float *>(b->kv.data);
    const auto *scores = static_cast<const float *>(b->scores.data);
    auto *previous_kv = static_cast<float *>(b->previous_kv.data);
    auto *previous_scores = static_cast<float *>(b->previous_scores.data);
    if (plan.pairs) {
        hipLaunchKernelGGL(pool_pairs, dim3(plan.pool.x), dim3(plan.pool.threads), 0, stream,
            static_cast<float *>(b->output.data), kv, scores, previous_kv, previous_scores,
            r->width, plan.pairs, (r->start & 1u) != 0);
        if (hipGetLastError() != hipSuccess)
            return false;
    }
    if (plan.carry.x) {
        const size_t offset = (size_t)plan.carry_row * r->width;
        hipLaunchKernelGGL(store_carry, dim3(plan.carry.x), dim3(plan.carry.threads), 0, stream,
            previous_kv, previous_scores, kv + offset, scores + offset, r->width);
        if (hipGetLastError() != hipSuccess)
            return false;
    }
    return true;
}
