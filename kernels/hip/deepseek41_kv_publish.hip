// SPDX-License-Identifier: MIT
// Compressed KV publication from antirez/ds4 b3f50180, ds4.c and
// rocm/ds4_rocm_{common,norm_rope}.cuh.
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
#include "lie/deepseek41_activation.h"
#include "lie/deepseek41_kv_publish.h"
#include "deepseek41_bf16.hpp"
#include "deepseek41_wave.hpp"
#include <hip/hip_fp16.h>

namespace {
constexpr uint32_t latent_width = LIE_DEEPSEEK41_HEAD_WIDTH;
constexpr uint32_t index_width = LIE_DEEPSEEK41_INDEX_WIDTH;
using lie::deepseek41_hip::bf16;
using lie::deepseek41_hip::wave_sum;

template<uint32_t width>
__global__ void rms_norm(float *data, const float *weights) {
    __shared__ float partial[256];
    const uint32_t lane = threadIdx.x;
    float *row = data + (size_t)blockIdx.x * width;
    float sum = 0.0f;
    for (uint32_t i = lane; i < width; i += blockDim.x) {
        const float x = row[i];
        sum += x * x;
    }
    partial[lane] = sum;
    __syncthreads();
    for (uint32_t step = blockDim.x / 2u; step; step /= 2u) {
        if (lane < step)
            partial[lane] += partial[lane + step];
        __syncthreads();
    }
    const float scale = rsqrtf(partial[0] / (float)width + LIE_DEEPSEEK41_RMS_EPSILON);
    for (uint32_t i = lane; i < width; i += blockDim.x)
        row[i] = bf16(row[i] * scale * weights[i]);
}

// DS4 reuses each token's F32 input across 32 F16 projection rows. Grid
// y batches the same independent singleton reductions without changing
// the F32 accumulation tree or narrowing the shared input.
__global__ void project_index(float *output, const __half *weights, const float *input) {
    __shared__ float staged[latent_width];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t unit = blockIdx.x * 32u + threadIdx.x / 32u;
    const float *x = input + (size_t)blockIdx.y * latent_width;
    for (uint32_t i = threadIdx.x; i < latent_width; i += blockDim.x)
        staged[i] = x[i];
    __syncthreads();
    const __half *w = weights + (size_t)unit * latent_width;
    float sum = 0.0f;
    for (uint32_t block = 0; block < latent_width; block += 256u) {
#pragma unroll
        for (uint32_t i = 0; i < 8u; ++i) {
            const uint32_t column = block + i * 32u + lane;
            sum += __half2float(w[column]) * staged[column];
        }
    }
    sum = wave_sum(sum);
    if (!lane)
        output[(size_t)blockIdx.y * index_width + unit] = bf16(sum);
}

bool copy_to(lie_deepseek41_device_span destination, size_t offset,
             lie_deepseek41_device_span source, size_t bytes, hipStream_t stream) {
    auto *out = static_cast<unsigned char *>(destination.data) + offset;
    return hipMemcpyAsync(out, source.data, bytes, hipMemcpyDeviceToDevice, stream) == hipSuccess;
}

bool finish_key(lie_deepseek41_device_span data, uint32_t width,
    const lie_deepseek41_kv_publish_plan &plan, uint32_t ratio,
    lie_deepseek41_activation_format format, void *stream) {
    const lie_deepseek41_rope_request rope = {
        width, 1, plan.rows, plan.first * ratio, ratio, true, false, false
    };
    const lie_deepseek41_activation_request quantize = {width, plan.rows, format};
    return lie_hip_deepseek41_rope(&rope, data, stream) &&
           lie_hip_deepseek41_quantize(&quantize, data, stream);
}
}

extern "C" bool lie_hip_deepseek41_kv_publish(const lie_deepseek41_kv_publish_request *r,
    const lie_deepseek41_kv_publish_buffers *b, void *opaque) {
    lie_deepseek41_kv_publish_plan plan;
    if (!lie_deepseek41_kv_publish_bind(r, b, &plan))
        return false;
    const auto stream = static_cast<hipStream_t>(opaque);
    if (r->ratio == 2u) {
        const lie_deepseek41_pool2_request request = {latent_width, r->start, r->rows};
        const lie_deepseek41_pool2_buffers buffers = {
            b->projected_kv, b->projected_scores, b->previous_kv, b->previous_scores, b->latent
        };
        if (!lie_hip_deepseek41_pool2(&request, &buffers, opaque))
            return false;
        if (!plan.rows)
            return true;
    } else {
        const lie_deepseek41_activation_request round = {latent_width, plan.rows, LIE_DEEPSEEK41_BF16};
        if (!copy_to(b->latent, 0, b->projected_kv, plan.latent_bytes, stream) ||
            !lie_hip_deepseek41_quantize(&round, b->latent, opaque))
            return false;
    }

    auto *latent = static_cast<float *>(b->latent.data);
    auto *index = static_cast<float *>(b->index_keys.data);
    hipLaunchKernelGGL(rms_norm<latent_width>, dim3(plan.rows), dim3(256), 0, stream,
        latent, static_cast<const float *>(b->latent_norm.data));
    if (hipGetLastError() != hipSuccess)
        return false;
    hipLaunchKernelGGL(project_index, dim3(index_width / 32u, plan.rows), dim3(1024), 0, stream,
        index, static_cast<const __half *>(b->index_projection.data), latent);
    if (hipGetLastError() != hipSuccess)
        return false;
    hipLaunchKernelGGL(rms_norm<index_width>, dim3(plan.rows), dim3(256), 0, stream,
        index, static_cast<const float *>(b->index_norm.data));
    if (hipGetLastError() != hipSuccess)
        return false;
    return finish_key(b->index_keys, index_width, plan, r->ratio, LIE_DEEPSEEK41_FP4_E8M0, opaque) &&
           copy_to(b->index_cache, plan.index_offset, b->index_keys, plan.index_bytes, stream) &&
           finish_key(b->latent, latent_width, plan, r->ratio, LIE_DEEPSEEK41_FP4_E4M3, opaque) &&
           copy_to(b->compressed_cache, plan.latent_offset, b->latent, plan.latent_bytes, stream);
}
