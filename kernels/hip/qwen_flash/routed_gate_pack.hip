// SPDX-License-Identifier: MIT
// Original two-row gated dot and SwiGLU from the ggml/Gufo numerical port.
// See kernels/hip/qwen_flash/moe_vector.hpp for its source pins and license.
#include "lie/hip_qwen_moe_vector.h"
#include "moe_dot.hpp"
#include "vector_math.hpp"

namespace lie::qwen_hip::moe_vector {
namespace {
constexpr unsigned width = 640, input_width = 2560, rows_per_wave = 2;
constexpr unsigned wave_size = 32, row_pairs = wave_size / rows_per_wave;
constexpr unsigned packed_blocks = 1024 / wave_size;
constexpr unsigned real_blocks = width / wave_size;

__launch_bounds__(row_pairs * 2 * wave_size, 1)
__global__ void RoutedGateUpPack(const void* __restrict__ gate, const void* __restrict__ up,
                                 const block_q8_1* __restrict__ input,
                                 const std::int32_t* __restrict__ ids,
                                 block_q8_1* __restrict__ packed) {
    constexpr auto dot = vec_dot_q4_K_q8_1;
    constexpr int qk = ggml_hip_type_traits<GGML_TYPE_Q4_K>::qk;
    constexpr int qi = ggml_hip_type_traits<GGML_TYPE_Q4_K>::qi;
    constexpr int vdr = VDR_Q4_K_Q8_1_MMVQ;
    constexpr int blocks_per_row = input_width / qk;
    constexpr int blocks_per_iter = vdr * wave_size / qi;
    const unsigned lane = threadIdx.x % wave_size;
    const unsigned wave = threadIdx.x / wave_size;
    const bool is_up = wave % 2;
    const unsigned packet_row = (wave / 2) * rows_per_wave;
    const unsigned row0 = blockIdx.x * wave_size + packet_row;
    const int id = ids[blockIdx.y];
    const unsigned expert = id < 0 ? 0u : static_cast<unsigned>(id);
    const auto* weights = is_up ? up : gate;
    const unsigned off = (expert * width + row0) * blocks_per_row;

    float sum[rows_per_wave]{};
    for (int k = lane / (qi / vdr); id >= 0 && k < blocks_per_row; k += blocks_per_iter) {
        const int kqs = vdr * (lane % (qi / vdr));
        const auto* x = input + k * (qk / QK8_1);
#pragma unroll
        for (unsigned r = 0; r < rows_per_wave; ++r)
            sum[r] += dot(weights, x, off + r * blocks_per_row + k, kqs);
    }
#pragma unroll
    for (unsigned r = 0; r < rows_per_wave; ++r)
        sum[r] = warp_reduce_sum<wave_size>(sum[r]);

    __shared__ float rows[2][wave_size];
    if (lane < rows_per_wave)
        rows[is_up][packet_row + lane] = isfinite(sum[lane]) ? sum[lane] : 0.0f;
    __syncthreads();

    if (wave == 0) {
        const float g = rows[0][lane], u = rows[1][lane];
        // The F32 store in the original gated projection rounds before quantization.
        const float x = __fmul_rn(g * (1.0f / (1.0f + __expf(-g))), u);
        const float amax = vector_math::warp_reduce_max<wave_size>(fabsf(x));
        const float sum_x = vector_math::warp_reduce_sum<wave_size>(x);
        const float d = amax / 127.0f;
        auto* out = packed + blockIdx.y * packed_blocks;
        out[blockIdx.x].qs[lane] = amax == 0.0f ? 0 : roundf(x / d);
        if (lane == 0) out[blockIdx.x].ds = make_half2(d, sum_x);
        if (blockIdx.x < packed_blocks - real_blocks) {
            auto& tail = out[real_blocks + blockIdx.x];
            tail.qs[lane] = 0;
            if (lane == 0) tail.ds = make_half2(0.0f, 0.0f);
        }
    }
}
}
}

extern "C" int lie_hip_qwen_moe_q4_gate_pack(const void* gate, const void* up,
    const void* input, const int32_t* ids, void* packed, void* queue) {
    using namespace lie::qwen_hip::moe_vector;
    if (!gate || !up || !input || !ids || !packed || input == packed ||
        reinterpret_cast<uintptr_t>(gate) % alignof(block_q4_K) ||
        reinterpret_cast<uintptr_t>(up) % alignof(block_q4_K) ||
        reinterpret_cast<uintptr_t>(input) % alignof(block_q8_1) ||
        reinterpret_cast<uintptr_t>(packed) % alignof(block_q8_1) ||
        reinterpret_cast<uintptr_t>(ids) % alignof(int32_t)) return -1;
    constexpr unsigned threads = row_pairs * 2 * wave_size;
    RoutedGateUpPack<<<dim3(real_blocks, 10), threads, 0, static_cast<hipStream_t>(queue)>>>(
        gate, up, static_cast<const block_q8_1*>(input), ids,
        static_cast<block_q8_1*>(packed));
    return hipGetLastError() == hipSuccess ? 0 : -3;
}
