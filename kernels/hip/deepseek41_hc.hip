// SPDX-License-Identifier: MIT
// HC collapse and expansion from antirez/ds4 b3f50180, rocm/ds4_rocm_hc.cuh.
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
#include "lie/deepseek41_hc.h"
#include "deepseek41_bf16.hpp"
#include "../../src/models/deepseek41_hc_math.h"

namespace {
using lie::deepseek41_hip::bf16;
constexpr uint32_t width = LIE_DEEPSEEK41_HIDDEN;
constexpr uint32_t channels = LIE_DEEPSEEK41_HC_CHANNELS;
constexpr uint32_t split_width = LIE_DEEPSEEK41_HC_SPLIT_WIDTH;
constexpr uint32_t residual_width = width * channels;

__global__ void split_weights(float *split, const float *mix, const float *scale,
                               const float *bias, uint32_t rows) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows)
        lie_deepseek41_hc_split_values(split + (size_t)row * split_width,
            mix + (size_t)row * split_width, scale, bias);
}

__global__ void collapse(float *output, const float *residual, const float *pre,
                         uint32_t prior_stride, uint32_t rows) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * width)
        return;
    const size_t row = i / width, dim = i % width;
    const float *values = residual + row * residual_width + dim;
    float result = 0.0f;
#pragma unroll
    for (uint32_t hc = 0; hc < channels; ++hc) {
        const float weight = prior_stride ? pre[row * prior_stride + hc] : (hc == 0 ? 1.0f : 0.0f);
        result += values[(size_t)hc * width] * weight;
    }
    output[i] = bf16(result);
}

__global__ void expand(float *output, const float *residual, const float *split,
                      const float *block, const float *add, lie_deepseek41_hc_expand_request r) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)r.rows * width)
        return;
    const size_t row = i / width, dim = i % width, at = row * residual_width + dim;
    const float *weights = split + row * split_width;
    const float *post = weights + channels, *coefficients = weights + 2u * channels;
    float projected = block[i];
    if (r.add) {
        projected += add[i];
        if (r.round_sum)
            projected = bf16(projected);
    }
    float prev[channels];
#pragma unroll
    for (uint32_t src = 0; src < channels; ++src)
        prev[src] = residual[at + (size_t)src * width];
#pragma unroll
    for (uint32_t dst = 0; dst < channels; ++dst) {
        float result = projected * post[dst];
#pragma unroll
        for (uint32_t src = 0; src < channels; ++src)
            result += prev[src] * coefficients[src * channels + dst];
        output[at + (size_t)dst * width] = bf16(result);
    }
}

bool launch_collapse(const lie_deepseek41_hc_collapse_buffers &b, lie_gpu_launch_grid grid,
    uint32_t stride, uint32_t rows, hipStream_t stream) {
    hipLaunchKernelGGL(collapse, dim3(grid.x), dim3(grid.threads), 0, stream,
        static_cast<float *>(b.collapsed.data), static_cast<const float *>(b.residual.data),
        static_cast<const float *>(b.prior.data), stride, rows);
    return hipGetLastError() == hipSuccess;
}
}

extern "C" bool lie_hip_deepseek41_hc_collapse(const lie_deepseek41_hc_prepare_request *r,
    const lie_deepseek41_hc_collapse_buffers *b, void *stream) {
    lie_deepseek41_hc_collapse_plan p;
    return lie_deepseek41_hc_collapse_bind(r, b, &p) &&
           launch_collapse(*b, p.grid, p.prior_stride, r->rows, static_cast<hipStream_t>(stream));
}

extern "C" bool lie_hip_deepseek41_hc_prepare(const lie_deepseek41_hc_prepare_request *r,
    const lie_deepseek41_hc_prepare_buffers *b, void *opaque) {
    lie_deepseek41_hc_prepare_plan p;
    if (!lie_deepseek41_hc_prepare_bind(r, b, &p))
        return false;
    const lie_deepseek41_rms_request normalize = {residual_width, r->rows, false, false};
    const lie_deepseek41_dense_buffers norm = {b->residual, {}, b->flat_norm};
    const lie_deepseek41_dense_request projection = {
        residual_width, split_width, r->rows, 1, LIE_GGUF_F16, false
    };
    const lie_deepseek41_dense_buffers project = {b->flat_norm, b->weights.projection, b->mix};
    if (!lie_hip_deepseek41_rms(&normalize, &norm, opaque) ||
        !lie_hip_deepseek41_dense(&projection, &project, opaque))
        return false;
    const auto stream = static_cast<hipStream_t>(opaque);
    hipLaunchKernelGGL(split_weights, dim3(p.split.x), dim3(p.split.threads), 0, stream,
        static_cast<float *>(b->split.data), static_cast<const float *>(b->mix.data),
        static_cast<const float *>(b->weights.scales.data), static_cast<const float *>(b->weights.bias.data),
        r->rows);
    if (hipGetLastError() != hipSuccess)
        return false;
    return launch_collapse({b->residual, b->prior, b->collapsed}, p.collapse, p.previous_stride, r->rows, stream);
}

extern "C" bool lie_hip_deepseek41_hc_expand(const lie_deepseek41_hc_expand_request *r,
    const lie_deepseek41_hc_expand_buffers *b, void *opaque) {
    lie_gpu_launch_grid grid;
    if (!lie_deepseek41_hc_expand_bind(r, b, &grid))
        return false;
    hipLaunchKernelGGL(expand, dim3(grid.x), dim3(grid.threads), 0, static_cast<hipStream_t>(opaque),
        static_cast<float *>(b->output.data), static_cast<const float *>(b->residual.data),
        static_cast<const float *>(b->split.data), static_cast<const float *>(b->block.data),
        static_cast<const float *>(b->add.data), *r);
    return hipGetLastError() == hipSuccess;
}
