// SPDX-License-Identifier: MIT
// Projection layout and gate math adapted from antirez/ds4 b3f50180.
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
#include "lie/deepseek41_engram_stage.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <rocblas/rocblas.h>
#include <cmath>

namespace {
constexpr unsigned input_width = LIE_DEEPSEEK41_ENGRAM_INPUT;
constexpr unsigned width = LIE_DEEPSEEK41_ENGRAM_HIDDEN;
constexpr unsigned output_width = LIE_DEEPSEEK41_ENGRAM_OUTPUT;
constexpr unsigned channels = LIE_DEEPSEEK41_ENGRAM_CHANNELS;

__device__ float wave_sum(float value) {
    for (int step = 16; step > 0; step >>= 1)
        value += __shfl_down(value, step, 32);
    return value;
}

__device__ float bf16(float value) {
    uint32_t bits = __float_as_uint(value);
    if ((bits & 0x7f800000u) != 0x7f800000u)
        bits += 0x7fffu + ((bits >> 16) & 1u);
    return __uint_as_float(bits & 0xffff0000u);
}

// DS4's shared-input singleton projection. Keep the float input and the
// original lane-local accumulation order before the gate's BF16 rounding.
__global__ void project_single(float *projected, const __half *weights, const float *input) {
    __shared__ float staged[input_width];
    const unsigned thread = threadIdx.x;
    const unsigned lane = thread & 31u;
    const unsigned output = blockIdx.x * 32u + thread / 32u;
    for (unsigned i = thread; i < input_width; i += blockDim.x)
        staged[i] = input[i];
    __syncthreads();
    const auto *row = weights + (size_t)output * input_width;
    float sum = 0.0f;
    for (unsigned block = 0; block < input_width; block += 256) {
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
            const unsigned column = block + i * 32 + lane;
            sum += __half2float(row[column]) * staged[column];
        }
    }
    sum = wave_sum(sum);
    if (lane == 0)
        projected[output] = sum;
}

__global__ void convert_input(__half *half_input, const float *input, size_t count) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        half_input[i] = __float2half_rn(input[i]);
}

__global__ void apply_engram(float *residual, const float *kv, const float *q_norm,
                             const float *k_norm, const uint8_t *mask, float eps) {
    const unsigned token = blockIdx.x;
    if (mask && !mask[token])
        return;
    const unsigned channel = threadIdx.x / 32u;
    const unsigned lane = threadIdx.x & 31u;
    float *res = residual + ((size_t)token * channels + channel) * width;
    const float *key = kv + (size_t)token * output_width + channel * width;
    const float *value = kv + (size_t)token * output_width + channels * width;
    q_norm += channel * width;
    k_norm += channel * width;
    float h2 = 0.0f, k2 = 0.0f, dot = 0.0f;
    for (unsigned i = lane; i < width; i += 32u) {
        const float h = res[i], k = bf16(key[i]);
        h2 += h * h;
        k2 += k * k;
        dot += h * (q_norm[i] * k_norm[i]) * k;
    }
    h2 = __shfl(wave_sum(h2), 0, 32);
    k2 = __shfl(wave_sum(k2), 0, 32);
    dot = __shfl(wave_sum(dot), 0, 32) *
        rsqrtf(h2 / width + eps) * rsqrtf(k2 / width + eps) * rsqrtf(float(width));
    const float gate = 1.0f / (1.0f + expf(-copysignf(sqrtf(fmaxf(fabsf(dot), 1.0e-6f)), dot)));
    for (unsigned i = lane; i < width; i += 32u)
        res[i] = bf16(res[i] + gate * bf16(value[i]));
}

bool can_project_batch(rocblas_handle handle, hipStream_t stream) {
    hipStream_t bound_stream;
    rocblas_pointer_mode mode;
    return handle && rocblas_get_stream(handle, &bound_stream) == rocblas_status_success &&
        bound_stream == stream && rocblas_get_pointer_mode(handle, &mode) == rocblas_status_success &&
        mode == rocblas_pointer_mode_host;
}
}

extern "C" bool lie_hip_deepseek41_engram_stage(const lie_deepseek41_engram_buffers *buffers,
    uint32_t rows, float eps, void *rocblas, void *opaque_stream) {
    lie_deepseek41_engram_stage_plan plan;
    if (!std::isfinite(eps) || eps <= 0.0f || !lie_deepseek41_engram_stage_bind(rows, buffers, &plan))
        return false;
    const auto stream = static_cast<hipStream_t>(opaque_stream);
    const auto handle = static_cast<rocblas_handle>(rocblas);
    const auto *src = static_cast<const float *>(buffers->field[LIE_ENGRAM_EMBEDDINGS].data);
    const auto *weights = static_cast<const __half *>(buffers->field[LIE_ENGRAM_PROJECTION].data);
    auto *projected = static_cast<float *>(buffers->field[LIE_ENGRAM_PROJECTED].data);
    if (rows == 1) {
        hipLaunchKernelGGL(project_single, dim3(plan.singleton.x), dim3(plan.singleton.threads),
                           0, stream, projected, weights, src);
        if (hipGetLastError() != hipSuccess)
            return false;
    } else {
        if (!can_project_batch(handle, stream))
            return false;
        auto *half_input = static_cast<__half *>(buffers->field[LIE_ENGRAM_HALF_INPUT].data);
        hipLaunchKernelGGL(convert_input, dim3(plan.convert.x), dim3(plan.convert.threads),
                           0, stream, half_input, src, (size_t)rows * input_width);
        const float alpha = 1.0f, beta = 0.0f;
        if (hipGetLastError() != hipSuccess ||
            rocblas_gemm_ex(handle, rocblas_operation_transpose, rocblas_operation_none,
                output_width, rows, input_width, &alpha,
                weights, rocblas_datatype_f16_r, input_width,
                half_input, rocblas_datatype_f16_r, input_width, &beta,
                projected, rocblas_datatype_f32_r, output_width,
                projected, rocblas_datatype_f32_r, output_width, rocblas_datatype_f32_r,
                rocblas_gemm_algo_standard, 0, 0) != rocblas_status_success)
            return false;
    }
    hipLaunchKernelGGL(apply_engram, dim3(plan.gate.x), dim3(plan.gate.threads), 0, stream,
        static_cast<float *>(buffers->field[LIE_ENGRAM_RESIDUAL].data), projected,
        static_cast<const float *>(buffers->field[LIE_ENGRAM_Q_NORM].data),
        static_cast<const float *>(buffers->field[LIE_ENGRAM_K_NORM].data),
        static_cast<const uint8_t *>(buffers->field[LIE_ENGRAM_TEXT_MASK].data), eps);
    return hipGetLastError() == hipSuccess;
}
