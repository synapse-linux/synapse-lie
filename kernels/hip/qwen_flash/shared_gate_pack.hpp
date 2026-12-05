// SPDX-License-Identifier: MIT
// Ordinary AR C1 shared expert. Qualification: halo-qwen-ar-c1-shared-gate-pack-20261204-r2.
#ifndef LIE_HIP_QWEN_FLASH_SHARED_GATE_PACK_HPP
#define LIE_HIP_QWEN_FLASH_SHARED_GATE_PACK_HPP

#include "vector_math.hpp"

namespace {
using namespace lie::qwen_hip::vector_math;
constexpr int shared_hidden = 2560, shared_width = 640, shared_lanes = 32, shared_waves = 8;
constexpr int shared_gate_blocks = shared_hidden / shared_lanes, shared_down_blocks = shared_width / shared_lanes;
constexpr int shared_packed_blocks = 1024 / shared_lanes, shared_rows_per_wave = shared_lanes / shared_waves;

__global__ __launch_bounds__(shared_waves * shared_lanes, 1)
void SharedQ8GateUpPack(const block_q8_0* __restrict__ up,
                       const block_q8_0* __restrict__ gate,
                       const block_q8_1* __restrict__ input,
                       block_q8_1* __restrict__ packed) {
    constexpr int dot_words = VDR_Q8_0_Q8_1_MMVQ;
    constexpr int lanes_per_block = QI8_0 / dot_words;
    constexpr int stride = shared_lanes / lanes_per_block;
    const int lane = threadIdx.x % shared_lanes;
    const int wave = threadIdx.x / shared_lanes;
    const int first = blockIdx.x * shared_lanes + wave * shared_rows_per_wave;
    const int first_word = dot_words * (lane % lanes_per_block);
    float up_sum[shared_rows_per_wave]{}, gate_sum[shared_rows_per_wave]{};
    for (int k = lane / lanes_per_block; k < shared_gate_blocks; k += stride) {
        const auto scale = __low2half(input[k].ds);
        int activation[dot_words];
#pragma unroll
        for (int i = 0; i < dot_words; ++i)
            activation[i] = get_int_b4(input[k].qs, first_word + i);
#pragma unroll
        for (int row = 0; row < shared_rows_per_wave; ++row) {
            const auto& u = up[(first + row) * shared_gate_blocks + k];
            const auto& g = gate[(first + row) * shared_gate_blocks + k];
            int u_codes[dot_words], g_codes[dot_words];
#pragma unroll
            for (int i = 0; i < dot_words; ++i) {
                u_codes[i] = get_int_b2(u.qs, first_word + i);
                g_codes[i] = get_int_b2(g.qs, first_word + i);
            }
            int u_dot = 0, g_dot = 0;
#pragma unroll
            for (int i = 0; i < dot_words; ++i) {
                u_dot = ggml_hip_dp4a(u_codes[i], activation[i], u_dot);
                g_dot = ggml_hip_dp4a(g_codes[i], activation[i], g_dot);
            }
            // The retained ordinary gate/up ISA rounds different first products.
            // Preserve that order before fusing each multiply with its add.
            const float act_scale = __half2float(scale);
            const float up_partial = __fmul_rn(__half2float(u.d), static_cast<float>(u_dot));
            const float gate_partial = __fmul_rn(act_scale, static_cast<float>(g_dot));
            up_sum[row] = __fmaf_rn(up_partial, act_scale, up_sum[row]);
            gate_sum[row] = __fmaf_rn(gate_partial, __half2float(g.d), gate_sum[row]);
        }
    }

    __shared__ float activated[shared_lanes];
#pragma unroll
    for (int row = 0; row < shared_rows_per_wave; ++row) {
        const float u = warp_reduce_sum<shared_lanes>(up_sum[row]);
        const float g = warp_reduce_sum<shared_lanes>(gate_sum[row]);
        if (lane == 0) activated[wave * shared_rows_per_wave + row] = u * ggml_hip_op_silu_single(g);
    }

    __syncthreads();
    if (wave == 0) {
        const float x = activated[lane];
        const float amax = warp_reduce_max<shared_lanes>(fabsf(x));
        const float sum = warp_reduce_sum<shared_lanes>(x);
        const float scale = amax / 127.0f;
        auto& payload = packed[blockIdx.x];
        payload.qs[lane] = amax == 0.0f ? 0 : roundf(x / scale);
        if (lane == 0) payload.ds = make_half2(scale, sum);

        // The ordinary contiguous quantizer pads from 640 to 1024 columns.
        if (blockIdx.x < shared_packed_blocks - shared_down_blocks) {
            auto& tail = packed[shared_down_blocks + blockIdx.x];
            tail.qs[lane] = 0;
            if (lane == 0) tail.ds = make_half2(0.0f, 0.0f);
        }
    }
}
}

#endif
