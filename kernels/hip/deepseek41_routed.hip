// SPDX-License-Identifier: MIT
// Streaming IQ2_XXS/Q2_K path adapted from antirez/ds4 b3f50180,
// rocm/ds4_rocm_moe.cuh and rocm/ds4_rocm_moe_launch.cuh.
// Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE.
#include "lie/deepseek41_routed.h"
#include "deepseek41_wave.hpp"
#include "deepseek41_routed_internal.h"
#include "quantized_dot.hpp"

namespace {
using lie::hip_formats::block_iq2_xxs;
using lie::hip_formats::block_q2_K;
using lie::hip_formats::block_q8_K;
using lie::hip_formats::iq2xxs_grid;
using lie::hip_formats::ksigns_iq2xs;
using lie::hip_dot::__vcmpne4;
using lie::hip_dot::__vsub4;
using lie::hip_quantized::get_int_b4;
using lie::hip_quantized::ggml_hip_dp4a;

constexpr uint32_t width = LIE_DEEPSEEK41_HIDDEN;
constexpr uint32_t middle_width = LIE_DEEPSEEK41_EXPERT_WIDTH;
constexpr uint32_t experts_per_row = LIE_DEEPSEEK41_EXPERTS_PER_TOKEN;
constexpr uint32_t qk = LIE_DEEPSEEK41_ROUTED_QK;
constexpr uint32_t input_blocks = width / qk, middle_blocks = middle_width / qk;
constexpr uint32_t gate_rows = LIE_DEEPSEEK41_ROUTED_GATE_ROWS;
constexpr uint32_t down_rows = LIE_DEEPSEEK41_ROUTED_DOWN_ROWS;
static_assert(width % qk == 0 && middle_width % qk == 0);
static_assert(middle_width % gate_rows == 0 && width % down_rows == 0);
static_assert(sizeof(block_iq2_xxs) == LIE_DEEPSEEK41_ROUTED_IQ2_BYTES);
static_assert(sizeof(block_q2_K) == LIE_DEEPSEEK41_ROUTED_Q2_BYTES);
static_assert(sizeof(block_q8_K) == LIE_DEEPSEEK41_ROUTED_Q8_BYTES);

__global__ void quantize_input(block_q8_K *output, const float *input) {
    __shared__ float parts[qk];
    __shared__ int8_t quants[qk];
    const uint32_t lane = threadIdx.x;
    const size_t block = (size_t)blockIdx.y * input_blocks + blockIdx.x;
    const float value = input[block * qk + lane];
    parts[lane] = value;
    __syncthreads();
    // Strict comparison keeps the first branch on equal magnitudes, as
    // in DS4's stride-halving tree. The scale depends on that value's sign.
    for (uint32_t stride = qk / 2u; stride; stride >>= 1u) {
        if (lane < stride && fabsf(parts[lane + stride]) > fabsf(parts[lane]))
            parts[lane] = parts[lane + stride];
        __syncthreads();
    }
    const float inverse = parts[0] == 0.0f ? 0.0f : -127.0f / parts[0];
    const bool valid = inverse != 0.0f && isfinite(inverse);
    const int code = valid ? (int)lrintf(inverse * value) : 0;
    const int8_t packed = (int8_t)min(127, max(-128, code));
    output[block].qs[lane] = packed;
    quants[lane] = packed;
    if (lane == 0u)
        output[block].d = valid ? 1.0f / inverse : 0.0f;
    __syncthreads();
    if (lane < qk / 16u) {
        int sum = 0;
#pragma unroll
        for (uint32_t i = 0; i < 16u; ++i)
            sum += quants[lane * 16u + i];
        output[block].bsums[lane] = (int16_t)sum;
    }
}

__device__ int dot_iq2(block_iq2_xxs const &weight, block_q8_K const &input) {
    int scaled = 0;
#pragma unroll
    for (uint32_t group = 0; group < qk / 32u; ++group) {
        const uint16_t *codes = weight.qs + 4u * group;
        const uint32_t ids = (uint32_t)codes[0] | ((uint32_t)codes[1] << 16u);
        const uint32_t signs_scale = (uint32_t)codes[2] | ((uint32_t)codes[3] << 16u);
        int sum = 0;
#pragma unroll
        for (uint32_t part = 0; part < 4u; ++part) {
            const uint64_t grid = iq2xxs_grid[(ids >> (part * 8u)) & 255u];
            const uint32_t signs = ksigns_iq2xs[(signs_scale >> (part * 7u)) & 127u] * 0x01010101u;
            const int low = (int)__vcmpne4(signs & 0x08040201u, 0u);
            const int high = (int)__vcmpne4(signs & 0x80402010u, 0u);
            const int8_t *values = input.qs + group * 32u + part * 8u;
            sum = ggml_hip_dp4a(__vsub4((int)(uint32_t)grid ^ low, low), get_int_b4(values, 0), sum);
            sum = ggml_hip_dp4a(__vsub4((int)(grid >> 32u) ^ high, high), get_int_b4(values, 1), sum);
        }
        scaled += (int)(2u * (signs_scale >> 28u) + 1u) * sum;
    }
    return scaled;
}

__device__ float iq2_q8(const block_iq2_xxs &weight, const block_q8_K &input) {
    return 0.125f * (__half2float(weight.d) * input.d) * (float)dot_iq2(weight, input);
}

__device__ float sum8(float value) {
    for (uint32_t stride = 4u; stride; stride >>= 1u)
        value += __shfl_down(value, stride, 8u);
    return value;
}

template<bool partial>
__global__ void gate_up(float *middle, const lie_deepseek41_routed_slot *slots,
                        const block_q8_K *input, const float *weights, uint32_t skip, uint32_t count) {
    const uint32_t lane = threadIdx.x & 7u;
    const uint32_t pair = blockIdx.y * experts_per_row + blockIdx.z - (partial ? skip : 0u);
    if constexpr (partial) {
        if (pair >= count)
            return;
    }
    const auto *gate = static_cast<const block_iq2_xxs *>(slots[pair].gate);
    const auto *up = static_cast<const block_iq2_xxs *>(slots[pair].up);
    input += (size_t)blockIdx.y * input_blocks;
    for (uint32_t rr = 0; rr < 4u; ++rr) {
        const uint32_t row = blockIdx.x * gate_rows + rr * 32u + threadIdx.x / 8u;
        float g = 0.0f, u = 0.0f;
        for (uint32_t b = lane; b < input_blocks; b += 8u) {
            g += iq2_q8(gate[row * input_blocks + b], input[b]);
            u += iq2_q8(up[row * input_blocks + b], input[b]);
        }
        g = sum8(g);
        u = sum8(u);
        if (lane == 0u) {
            constexpr float limit = LIE_DEEPSEEK41_SWIGLU_LIMIT;
            if (g > limit) g = limit;
            if (u > limit) u = limit;
            if (u < -limit) u = -limit;
            middle[(size_t)pair * middle_width + row] = (g / (1.0f + expf(-g))) * u * weights[pair];
        }
    }
}

template<bool partial>
__global__ void down(float *output, const lie_deepseek41_routed_slot *slots, const float *middle,
                     float *carry, uint32_t skip, uint32_t count, uint32_t row_offset) {
    const uint32_t lane = threadIdx.x % 32u;
    const uint32_t row = blockIdx.x * down_rows + threadIdx.x / 32u;
    const uint32_t token = blockIdx.y + (partial ? row_offset : 0u);
    const uint32_t base = token * experts_per_row;
    const lie_deepseek41_routed_slice slice = partial ? lie_deepseek41_routed_row_slice(token, skip, count)
        : lie_deepseek41_routed_slice{base, base + experts_per_row, false, false};
    const uint32_t carry_at = row * 32u + lane;
    float sum = slice.resume ? carry[carry_at] : 0.0f;
#pragma unroll 1
    for (size_t slot = slice.first; slot < slice.end; ++slot) {
        const auto *weights = static_cast<const block_q2_K *>(slots[slot].down) + row * middle_blocks;
        const float *x = middle + slot * middle_width;
        for (uint32_t b = 0; b < middle_blocks; ++b) {
            const block_q2_K &w = weights[b];
            const float d = __shfl(lane == 0u ? __low2float(w.dm) : 0.0f, 0, 32u);
            const float dmin = __shfl(lane == 0u ? __high2float(w.dm) : 0.0f, 0, 32u);
#pragma unroll
            for (uint32_t col = 0; col < 8u; ++col) {
                const uint32_t index = col * 32u + lane;
                sum += lie_deepseek41_routed_q2_value(w.scales, w.qs, index, d, dmin) * x[b * qk + index];
            }
        }
    }
    if constexpr (partial) {
        if (slice.save) {
            carry[carry_at] = sum;
            return;
        }
    }
    sum = lie::deepseek41_hip::wave_sum(sum);
    if (lane == 0u)
        output[(size_t)token * width + row] = sum;
}

dim3 blocks(lie_gpu_launch_grid grid) { return dim3(grid.x, grid.y, grid.z); }

template<bool partial>
bool enqueue(uint32_t rows, uint32_t first, uint32_t count,
             const lie_deepseek41_routed_buffers *b, void *opaque) {
    lie_deepseek41_routed_plan p;
    if (!lie_deepseek41_routed_window_bind(rows, first, count, b, &p))
        return false;
    const auto stream = static_cast<hipStream_t>(opaque);
    const auto *slots = static_cast<const lie_deepseek41_routed_slot *>(b->slots.data);
    auto *q8 = static_cast<block_q8_K *>(b->input_q8.data);
    auto *middle = static_cast<float *>(b->middle.data);
    auto *carry = static_cast<float *>(b->lane_carry.data);
    auto *out = static_cast<float *>(b->output.data) + (size_t)p.first_row * width;
    const auto *normalized = static_cast<const float *>(b->normalized.data) + (size_t)p.first_row * width;
    const auto *weights = static_cast<const float *>(b->weights.data) + first;
    const uint32_t skip = first % experts_per_row;
    hipLaunchKernelGGL(quantize_input, blocks(p.quantize), dim3(p.quantize.threads), 0, stream,
        q8, normalized);
    if (hipGetLastError() != hipSuccess)
        return false;
    hipLaunchKernelGGL(gate_up<partial>, blocks(p.gate_up), dim3(p.gate_up.threads), 0, stream,
        middle, slots, q8, weights, skip, count);
    if (hipGetLastError() != hipSuccess)
        return false;
    hipLaunchKernelGGL(down<partial>, blocks(p.down), dim3(p.down.threads), 0, stream,
        out, slots, middle, carry, skip, count, 0u);
    if (hipGetLastError() != hipSuccess)
        return false;
    // The same carry row cannot be read for the first token and written
    // for another token in one unordered grid. Run the tail afterwards.
    if (p.down_tail.y != 0u) {
        hipLaunchKernelGGL(down<partial>, blocks(p.down_tail), dim3(p.down_tail.threads), 0, stream,
            out, slots, middle, carry, skip, count, p.down.y);
        return hipGetLastError() == hipSuccess;
    }
    return true;
}
}

extern "C" bool lie_hip_deepseek41_routed(uint32_t rows, const lie_deepseek41_routed_buffers *b, void *opaque) {
    return enqueue<false>(rows, 0u, rows * experts_per_row, b, opaque);
}

extern "C" bool lie_hip_deepseek41_routed_window(uint32_t rows, uint32_t first, uint32_t count,
    const lie_deepseek41_routed_buffers *b, void *opaque) {
    if (first == 0u && count == rows * experts_per_row)
        return lie_hip_deepseek41_routed(rows, b, opaque);
    return enqueue<true>(rows, first, count, b, opaque);
}
