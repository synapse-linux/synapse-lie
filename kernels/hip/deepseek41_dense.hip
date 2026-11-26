// SPDX-License-Identifier: MIT
// F32 and encoded-weight projections from antirez/ds4 b3f50180
// (rocm/ds4_rocm_common.cuh, ds4_rocm_q8.cuh and ds4_rocm_norm_rope.cuh).
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
#include "lie/deepseek41_dense.h"
#include "deepseek41_bf16.hpp"
#include "deepseek41_wave.hpp"
#include <hip/hip_fp16.h>
#include <cstdlib>
#include <cstring>

namespace {
using lie::deepseek41_hip::bf16;
using lie::deepseek41_hip::wave_sum;

__device__ float q8_weight(const unsigned char *block, uint32_t lane) {
    const float local = lane == 0u
        ? __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t *>(block))) : 0.0f;
    const float scale = __shfl(local, 0, 32);
    return scale * (float)reinterpret_cast<const int8_t *>(block + 2u)[lane];
}

template<uint32_t type>
__device__ float dot(const unsigned char *weights, const float *input, uint32_t width, uint32_t lane) {
    float result = 0.0f;
    if constexpr (type == LIE_GGUF_Q8_0) {
        for (uint32_t i = 0; i < width / 32u; ++i) {
            const unsigned char *block = weights + (size_t)i * 34u;
            result += q8_weight(block, lane) * input[i * 32u + lane];
        }
    } else if constexpr (type == LIE_GGUF_F16) {
        const auto *row = reinterpret_cast<const __half *>(weights);
        uint32_t i = lane;
        for (; i + 224u < width; i += 256u) {
#pragma unroll
            for (uint32_t j = 0; j < 8u; ++j)
                result += __half2float(row[i + j * 32u]) * input[i + j * 32u];
        }
        for (; i < width; i += 32u)
            result += __half2float(row[i]) * input[i];
    } else {
        const auto *row = reinterpret_cast<const float *>(weights);
        for (uint32_t i = lane; i < width; i += 32u)
            result += row[i] * input[i];
    }
    return wave_sum(result);
}

template<uint32_t type, bool shared_input>
__global__ void projection(float *output, const unsigned char *weights, const float *input,
                           lie_deepseek41_dense_request r, size_t weight_row_bytes) {
    extern __shared__ float staged[];
    const uint32_t token = blockIdx.y, group = blockIdx.z;
    const uint32_t column = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u;
    const uint32_t lane = threadIdx.x & 31u;
    const float *x = input + ((size_t)token * r.groups + group) * r.inputs;
    if constexpr (shared_input) {
        for (uint32_t i = threadIdx.x; i < r.inputs; i += blockDim.x)
            staged[i] = x[i];
        __syncthreads();
        x = staged;
    }
    if (column >= r.outputs)
        return;
    const unsigned char *w = weights + ((size_t)group * r.outputs + column) * weight_row_bytes;
    float sum = dot<type>(w, x, r.inputs, lane);
    if (lane == 0)
        output[((size_t)token * r.groups + group) * r.outputs + column] = r.round_bf16 ? bf16(sum) : sum;
}

// Two PP2048 tokens share the same decoded Q8_0 weight. Each lane
// maintains the original accumulation order for each token.
__global__ void projection_q8_pair(float *output, const unsigned char *weights, const float *input,
                                   lie_deepseek41_dense_request r, size_t weight_row_bytes) {
    extern __shared__ float staged[];
    float *first_input = staged;
    float *second_input = staged + r.inputs;
    const uint32_t group = blockIdx.z;
    const uint32_t token = 2u * blockIdx.y;
    const size_t row = (size_t)token * r.groups + group;
    const float *first = input + row * r.inputs;
    const float *second = first + (size_t)r.groups * r.inputs;
    for (uint32_t i = threadIdx.x; i < r.inputs; i += blockDim.x) {
        first_input[i] = first[i];
        second_input[i] = second[i];
    }
    __syncthreads();

    const uint32_t column = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u;
    if (column >= r.outputs)
        return;
    const uint32_t lane = threadIdx.x & 31u;
    const unsigned char *w = weights + ((size_t)group * r.outputs + column) * weight_row_bytes;
    float first_sum = 0.0f;
    float second_sum = 0.0f;
    for (uint32_t i = 0; i < r.inputs / 32u; ++i) {
        const float value = q8_weight(w + (size_t)i * 34u, lane);
        first_sum += value * first_input[i * 32u + lane];
        second_sum += value * second_input[i * 32u + lane];
    }
    first_sum = wave_sum(first_sum);
    second_sum = wave_sum(second_sum);
    if (!lane) {
        output[row * r.outputs + column] = r.round_bf16 ? bf16(first_sum) : first_sum;
        output[(row + r.groups) * r.outputs + column] = r.round_bf16 ? bf16(second_sum) : second_sum;
    }
}

// Match grouped_q8_0_a_partial16_w32_kernel and q8_partial_sum8_kernel
// in the pinned DS4 AMD backend while keeping partials in registers.
constexpr uint32_t attention_a_inputs = 4096u, attention_a_outputs = 1024u;
constexpr size_t attention_a_row_bytes = attention_a_inputs / 32u * 34u;

template<unsigned tokens>
__global__ void projection_q8_grouped_ordered(float *output, const unsigned char *weights, const float *input) {
    extern __shared__ float staged[];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t group = blockIdx.z;
    const uint32_t column = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u;
    const size_t row = (size_t)tokens * blockIdx.y * LIE_DEEPSEEK41_OUTPUT_GROUPS + group;
    for (uint32_t i = threadIdx.x; i < attention_a_inputs; i += blockDim.x) {
        staged[i] = input[row * attention_a_inputs + i];
        if constexpr (tokens == 2)
            staged[attention_a_inputs + i] = input[(row + LIE_DEEPSEEK41_OUTPUT_GROUPS) * attention_a_inputs + i];
    }
    __syncthreads();

    const unsigned char *w = weights + ((size_t)group * attention_a_outputs + column) * attention_a_row_bytes;
    float total[tokens] = {};
    // Use DS4's eight ordered partials across 16 Q8 blocks each.
#pragma clang loop unroll(disable)
    for (uint32_t split = 0; split < 8u; ++split) {
        float partial[tokens] = {};
#pragma clang loop unroll(disable)
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint32_t block = split * 16u + j;
            const float weight = q8_weight(w + (size_t)block * 34u, lane);
#pragma unroll
            for (uint32_t i = 0; i < tokens; ++i)
                partial[i] += weight * staged[i * attention_a_inputs + block * 32u + lane];
        }
#pragma unroll
        for (uint32_t i = 0; i < tokens; ++i)
            total[i] += wave_sum(partial[i]);
    }
    if (!lane) {
#pragma unroll
        for (uint32_t i = 0; i < tokens; ++i)
            output[(row + i * LIE_DEEPSEEK41_OUTPUT_GROUPS) * attention_a_outputs + column] = bf16(total[i]);
    }
}

// Wide F16 singleton uses DS4's ordered contiguous chunks, not a wave tree.
__global__ void projection_f16_ordered(float *output, const __half *weights, const float *input,
                                       lie_deepseek41_dense_request r) {
    __shared__ float partial[32];
    const uint32_t group = blockIdx.z, unit = blockIdx.x, lane = threadIdx.x;
    const uint32_t chunk = (r.inputs + 31u) / 32u;
    const uint32_t begin = lane * chunk, end = min(r.inputs, begin + chunk);
    const __half *w = weights + ((size_t)group * r.outputs + unit) * r.inputs;
    const float *x = input + (size_t)group * r.inputs;
    float sum = 0.0f;
    for (uint32_t i = begin; i < end; ++i)
        sum += __half2float(w[i]) * x[i];
    partial[lane] = sum;
    __syncthreads();
    if (!lane) {
        float total = 0.0f;
        for (uint32_t i = 0; i < 32u; ++i)
            total += partial[i];
        output[(size_t)group * r.outputs + unit] = r.round_bf16 ? bf16(total) : total;
    }
}

__global__ void rms_norm(float *output, const float *input, const float *weights,
                          lie_deepseek41_rms_request r) {
    __shared__ float sum[256];
    const uint32_t lane = threadIdx.x;
    output += (size_t)blockIdx.x * r.width;
    input += (size_t)blockIdx.x * r.width;
    float local = 0.0f;
    for (uint32_t i = lane; i < r.width; i += blockDim.x) {
        const float value = input[i];
        local += value * value;
    }
    sum[lane] = local;
    __syncthreads();
    for (uint32_t step = blockDim.x / 2u; step; step /= 2u) {
        if (lane < step)
            sum[lane] += sum[lane + step];
        __syncthreads();
    }
    const float scale = rsqrtf(sum[0] / (float)r.width + LIE_DEEPSEEK41_RMS_EPSILON);
    for (uint32_t i = lane; i < r.width; i += blockDim.x) {
        float value = input[i] * scale;
        if (r.weighted)
            value *= weights[i];
        output[i] = r.round_bf16 ? bf16(value) : value;
    }
}
}

extern "C" bool lie_hip_deepseek41_dense(const lie_deepseek41_dense_request *r,
    const lie_deepseek41_dense_buffers *b, void *opaque) {
    lie_deepseek41_dense_plan plan;
    if (!lie_deepseek41_dense_bind(r, b, &plan))
        return false;
    const auto stream = static_cast<hipStream_t>(opaque);
    static const bool pair_enabled = [] {
        const char *value = std::getenv("LIE_DS41_Q8_PAIR_PREFILL");
        return !value || std::strcmp(value, "1") == 0;
    }();
    const bool pair = pair_enabled && r->type == LIE_GGUF_Q8_0 && r->rows == 2048u &&
                      r->inputs <= LIE_DEEPSEEK41_HIDDEN;
    if (r->type == LIE_GGUF_Q8_0 && r->round_bf16 && r->groups == LIE_DEEPSEEK41_OUTPUT_GROUPS &&
        r->inputs == attention_a_inputs && r->outputs == attention_a_outputs) {
        const auto kernel = pair ? projection_q8_grouped_ordered<2> : projection_q8_grouped_ordered<1>;
        const uint32_t tokens = pair ? 2u : 1u;
        hipLaunchKernelGGL(kernel, dim3(plan.grid.x, plan.grid.y / tokens, plan.grid.z),
            dim3(plan.grid.threads), tokens * plan.shared_bytes, stream, static_cast<float *>(b->output.data),
            static_cast<const unsigned char *>(b->weights.data), static_cast<const float *>(b->input.data));
        return hipGetLastError() == hipSuccess;
    }
    if (pair) {
        hipLaunchKernelGGL(projection_q8_pair, dim3(plan.grid.x, plan.grid.y / 2u, plan.grid.z),
            dim3(plan.grid.threads), 2u * plan.shared_bytes, stream, static_cast<float *>(b->output.data),
            static_cast<const unsigned char *>(b->weights.data), static_cast<const float *>(b->input.data),
            *r, plan.weight_row_bytes);
        return hipGetLastError() == hipSuccess;
    }
    if (plan.grid.threads == 32u) {
        hipLaunchKernelGGL(projection_f16_ordered, dim3(plan.grid.x, 1, plan.grid.z), dim3(32),
            0, stream, static_cast<float *>(b->output.data), static_cast<const __half *>(b->weights.data),
            static_cast<const float *>(b->input.data), *r);
        return hipGetLastError() == hipSuccess;
    }
    using submission = decltype(&projection<LIE_GGUF_F32, true>);
    submission kernel;
    switch (r->type) {
    case LIE_GGUF_F32: kernel = plan.shared_bytes ? projection<LIE_GGUF_F32, true> : projection<LIE_GGUF_F32, false>; break;
    case LIE_GGUF_F16: kernel = plan.shared_bytes ? projection<LIE_GGUF_F16, true> : projection<LIE_GGUF_F16, false>; break;
    case LIE_GGUF_Q8_0: kernel = plan.shared_bytes ? projection<LIE_GGUF_Q8_0, true> : projection<LIE_GGUF_Q8_0, false>; break;
    default: return false;
    }
    hipLaunchKernelGGL(kernel, dim3(plan.grid.x, plan.grid.y, plan.grid.z), dim3(plan.grid.threads),
        plan.shared_bytes, stream, static_cast<float *>(b->output.data),
        static_cast<const unsigned char *>(b->weights.data), static_cast<const float *>(b->input.data),
        *r, plan.weight_row_bytes);
    return hipGetLastError() == hipSuccess;
}

extern "C" bool lie_hip_deepseek41_rms(const lie_deepseek41_rms_request *r,
    const lie_deepseek41_dense_buffers *b, void *opaque) {
    lie_deepseek41_rms_plan plan;
    if (!lie_deepseek41_rms_bind(r, b, &plan))
        return false;
    hipLaunchKernelGGL(rms_norm, dim3(plan.grid.x), dim3(plan.grid.threads),
        0, static_cast<hipStream_t>(opaque), static_cast<float *>(b->output.data),
        static_cast<const float *>(b->input.data), static_cast<const float *>(b->weights.data), *r);
    return hipGetLastError() == hipSuccess;
}
