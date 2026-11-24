// SPDX-License-Identifier: MIT
// Embedding layout from antirez/ds4 b3f50180, rocm/ds4_rocm_common.cuh.
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
#include "lie/deepseek41_token_io.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {
template<bool visual>
__global__ void embed(float *out, const int32_t *tokens, const __half *embedding,
                      const float *image, uint32_t rows) {
    constexpr uint32_t width = LIE_DEEPSEEK41_HIDDEN;
    constexpr uint32_t channels = LIE_DEEPSEEK41_HC_CHANNELS;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width)
        return;
    const uint32_t row = i / width, dim = i % width;
    float value;
    if constexpr (visual) {
        value = image[i];
    } else {
        const uint32_t token = (uint32_t)tokens[row];
        const uint32_t index = token < LIE_DEEPSEEK41_VOCABULARY ? token : 0u;
        value = __half2float(embedding[(size_t)index * width + dim]);
    }
    float *target = out + (size_t)row * channels * width + dim;
#pragma unroll
    for (uint32_t hc = 0u; hc < channels; ++hc)
        target[hc * width] = value;
}
}

extern "C" bool lie_hip_deepseek41_embed(const lie_deepseek41_gguf_catalog *catalog,
    const lie_deepseek41_embed_request *r, const lie_deepseek41_embed_buffers *b, void *stream) {
    lie_gpu_launch_grid grid;
    if (!lie_deepseek41_embed_bind(catalog, r, b, &grid))
        return false;
    auto kernel = r->visual ? embed<true> : embed<false>;
    hipLaunchKernelGGL(kernel, dim3(grid.x), dim3(grid.threads), 0, static_cast<hipStream_t>(stream),
        static_cast<float *>(b->residual.data), static_cast<const int32_t *>(b->tokens.data),
        static_cast<const __half *>(b->embedding.data), static_cast<const float *>(b->visual_rows.data), r->rows);
    return hipGetLastError() == hipSuccess;
}
