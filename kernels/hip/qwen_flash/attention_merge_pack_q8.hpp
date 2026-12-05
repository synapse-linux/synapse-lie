// SPDX-License-Identifier: MIT
// Ordered split merge, sigmoid and native Q8_1 helpers from the Gufo and ggml ports.
#ifndef LIE_HIP_QWEN_ATTENTION_MERGE_PACK_HPP
#define LIE_HIP_QWEN_ATTENTION_MERGE_PACK_HPP
#include "scalar.hpp"
#include "vector_math.hpp"

namespace {
using lie::qwen_hip::scalar::SigmoidF;
using lie::qwen_hip::vector_math::block_q8_1;
using lie::qwen_hip::vector_math::warp_reduce_max;
using lie::qwen_hip::vector_math::warp_reduce_sum;
constexpr unsigned dim = 256, lanes = 32;

__global__ void AttentionMergeSigmoidPack(const float* __restrict__ partials,
    const float* __restrict__ gate, block_q8_1* __restrict__ output, unsigned split_count) {
    const unsigned h = blockIdx.x;
    const unsigned i = threadIdx.x;
    const auto* base = partials + h * split_count * (dim + 2);
    float m = -INFINITY;
    for (unsigned s = 0; s < split_count; ++s)
        m = fmaxf(m, base[s * (dim + 2)]);
    float l = 0.0f;
    float acc = 0.0f;
    for (unsigned s = 0; s < split_count; ++s) {
        const auto* part = base + s * (dim + 2);
        const float ms = part[0];
        const float scale = ms == -INFINITY ? 0.0f : __expf(ms - m);
        l += part[1] * scale;
        acc += part[2 + i] * scale;
    }
    float merged = acc / l;
    // Keep the native F32 store boundary before applying the gate.
    asm volatile("" : "+v"(merged));
    const unsigned index = h * dim + i;
    const float sigmoid = SigmoidF(gate[index]);
    float x;
    // The standalone gate publishes a rounded product before the first
    // quantizer add. Prevent fast-math contraction across that boundary.
    asm volatile("v_mul_f32 %0, %1, %2" : "=v"(x) : "v"(merged), "v"(sigmoid));
    const float amax = warp_reduce_max<lanes>(fabsf(x));
    const float sum = warp_reduce_sum<lanes>(x);
    const float d = amax / 127.0f;
    auto& block = output[index / lanes];
    const unsigned lane = i % lanes;
    block.qs[lane] = amax == 0.0f ? 0 : roundf(x / d);
    if (lane == 0) block.ds = make_half2(d, sum);
}
}
#endif
