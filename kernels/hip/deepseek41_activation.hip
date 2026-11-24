// SPDX-License-Identifier: MIT
// Activation rounding and RoPE from antirez/ds4 b3f50180, ds4_deepseek41_cuda.cuh
// and rocm/ds4_rocm_norm_rope.cuh.
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
#include "lie/deepseek41_activation.h"
#include "deepseek41_bf16.hpp"

namespace {
using lie::deepseek41_hip::bf16;

__device__ float pow2_ceil(float value) {
    const uint32_t bits = __float_as_uint(value);
    return __uint_as_float((bits & 0x7f800000u) + ((bits & 0x007fffffu) ? 0x00800000u : 0u));
}

__device__ float e4m3_value(int code) {
    const int exponent = (code >> 3) & 15, mantissa = code & 7;
    if (!exponent)
        return (float)mantissa * 0.001953125f;
    return (1.0f + (float)mantissa * 0.125f) * exp2f((float)exponent - 7.0f);
}

__device__ float e4m3(float input) {
    const float value = fminf(input, 448.0f);
    int low = 0, high = 126;
    while (low < high) {
        const int middle = (low + high + 1) >> 1;
        if (e4m3_value(middle) <= value)
            low = middle;
        else
            high = middle - 1;
    }
    if (low < 126) {
        const float distance = fabsf(value - e4m3_value(low));
        const float next = fabsf(value - e4m3_value(low + 1));
        if (next < distance || (next == distance && (low & 1)))
            ++low;
    }
    return e4m3_value(low);
}

__device__ float e2m1(float input) {
    constexpr float codebook[] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    const float value = fminf(input, 6.0f);
    int best = 0;
    float distance = value;
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        const float next = fabsf(value - codebook[i]);
        if (next < distance || (next == distance && !(i & 1) && (best & 1))) {
            best = i;
            distance = next;
        }
    }
    return codebook[best];
}

__global__ void round_bf16(float *data, size_t count) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        data[i] = bf16(data[i]);
}

template<lie_deepseek41_activation_format format>
__global__ void quantize(float *data, size_t groups) {
    constexpr uint32_t width = format == LIE_DEEPSEEK41_FP4_E4M3 ? 16u : 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const size_t group = (size_t)blockIdx.x * 8u + threadIdx.x / 32u;
    if (group >= groups)
        return;
    const size_t i = group * width + lane;
    const float value = lane < width ? bf16(data[i]) : 0.0f;
    float peak = fabsf(value);
    for (uint32_t step = 16u; step; step /= 2u)
        peak = fmaxf(peak, __shfl_down(peak, step, 32));
    peak = __shfl(peak, 0, 32);
    float scale, quantized;
    if constexpr (format == LIE_DEEPSEEK41_FP8_E8M0) {
        scale = pow2_ceil(__fmul_rn(fmaxf(peak, 1.0e-4f), 1.0f / 448.0f));
        quantized = e4m3(__fdiv_rn(fabsf(value), scale));
    } else {
        if constexpr (format == LIE_DEEPSEEK41_FP4_E4M3)
            scale = e4m3(__fdiv_rn(fmaxf(peak, 0.01171875f), 6.0f));
        else
            scale = pow2_ceil(__fmul_rn(fmaxf(peak, 0x1.8p-124f), 1.0f / 6.0f));
        quantized = e2m1(__fdiv_rn(fabsf(value), scale));
    }
    if (lane < width)
        data[i] = bf16(__fmul_rn(copysignf(quantized, value), scale));
}

struct RopeArgs {
    uint32_t width, heads, rows, start, stride;
    bool inverse;
    float frequencies[LIE_DEEPSEEK41_ROTARY_WIDTH / 2u];
};

__global__ void rope(float *data, RopeArgs args) {
    const uint32_t lane = threadIdx.x & 31u;
    const size_t head = (size_t)blockIdx.x * 8u + threadIdx.x / 32u;
    if (head >= (size_t)args.heads * args.rows)
        return;
    const uint32_t position = args.start + (uint32_t)(head / args.heads) * args.stride;
    const float theta = __fmul_rn((float)position, args.frequencies[lane]);
    // DS4 uses double range reduction for the rounded F32 phase at long positions.
    const float c = (float)cos((double)theta);
    const float s = (args.inverse ? -1.0f : 1.0f) * (float)sin((double)theta);
    const size_t i = head * args.width + args.width - LIE_DEEPSEEK41_ROTARY_WIDTH + lane * 2u;
    const float re = data[i], im = data[i + 1u];
    data[i] = bf16(__fsub_rn(__fmul_rn(re, c), __fmul_rn(im, s)));
    data[i + 1u] = bf16(__fadd_rn(__fmul_rn(re, s), __fmul_rn(im, c)));
}
}

extern "C" bool lie_hip_deepseek41_quantize(const lie_deepseek41_activation_request *r,
    lie_deepseek41_device_span span, void *opaque) {
    lie_deepseek41_activation_plan plan;
    if (!lie_deepseek41_activation_plan_make(r, &plan) || !lie_deepseek41_activation_span_valid(span, plan.bytes))
        return false;
    const auto stream = static_cast<hipStream_t>(opaque);
    auto *data = static_cast<float *>(span.data);
    const dim3 grid(plan.grid.x), threads(plan.grid.threads);
    const size_t groups = plan.bytes / sizeof(float) / plan.block;
    if (r->format == LIE_DEEPSEEK41_BF16) {
        hipLaunchKernelGGL(round_bf16, grid, threads, 0, stream, data, groups);
    } else {
        using kernel_type = decltype(&quantize<LIE_DEEPSEEK41_FP8_E8M0>);
        kernel_type kernel;
        switch (r->format) {
        case LIE_DEEPSEEK41_FP8_E8M0: kernel = quantize<LIE_DEEPSEEK41_FP8_E8M0>; break;
        case LIE_DEEPSEEK41_FP4_E8M0: kernel = quantize<LIE_DEEPSEEK41_FP4_E8M0>; break;
        case LIE_DEEPSEEK41_FP4_E4M3: kernel = quantize<LIE_DEEPSEEK41_FP4_E4M3>; break;
        default: return false;
        }
        hipLaunchKernelGGL(kernel, grid, threads, 0, stream, data, groups);
    }
    return hipGetLastError() == hipSuccess;
}

extern "C" bool lie_hip_deepseek41_rope(const lie_deepseek41_rope_request *r,
    lie_deepseek41_device_span span, void *opaque) {
    lie_deepseek41_rope_plan plan;
    if (!lie_deepseek41_rope_plan_make(r, &plan) || !lie_deepseek41_activation_span_valid(span, plan.bytes))
        return false;
    const auto stream = static_cast<hipStream_t>(opaque);
    auto *data = static_cast<float *>(span.data);
    if (plan.round.x) {
        hipLaunchKernelGGL(round_bf16, dim3(plan.round.x), dim3(plan.round.threads),
            0, stream, data, plan.bytes / sizeof(float));
        if (hipGetLastError() != hipSuccess)
            return false;
    }
    RopeArgs args = {r->width, r->heads, r->rows, r->start, r->stride, r->inverse, {}};
    __builtin_memcpy(args.frequencies, plan.frequencies, sizeof(args.frequencies));
    hipLaunchKernelGGL(rope, dim3(plan.grid.x), dim3(plan.grid.threads), 0, stream, data, args);
    return hipGetLastError() == hipSuccess;
}
