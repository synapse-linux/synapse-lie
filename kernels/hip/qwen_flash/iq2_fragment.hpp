// SPDX-License-Identifier: MIT
// Adapted from the owned iq2_ordered dot, originating in ggml/Gufo (MIT).
// Original licenses and pins are retained in quantized_dot.hpp and gufo-NOTICE.
#ifndef LIE_HIP_QWEN_IQ2_FRAGMENT_HPP
#define LIE_HIP_QWEN_IQ2_FRAGMENT_HPP
#include <cstdint>
#include "../quantized_dot.hpp"

namespace lie::hip_dot::iq2_ordered {
struct WeightFragment {
  int grid[8];
  int local_scale;
  float weight_scale;

  __device__ __forceinline__ WeightFragment(const void* weights, int block, int iqs) {
    const auto* w = static_cast<const block_iq2_xxs*>(weights) + block;
    const std::uint32_t codes = get_int_b2(w->qs, iqs);
    const std::uint32_t aux = get_int_b2(w->qs, iqs + 1);
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
      const auto index = (codes >> (8 * pair)) & 255u;
      const uint2 value = reinterpret_cast<const uint2*>(iq2xxs_grid)[index];
      const std::uint32_t sign7 = (aux >> (7 * pair)) & 127u;
      const std::uint32_t signs = sign7 | ((__popc(sign7) & 1u) << 7u);
      const std::uint32_t add0 = ((signs & 15u) * 0x00204081u) & 0x01010101u;
      const std::uint32_t add1 = ((signs >> 4u) * 0x00204081u) & 0x01010101u;
      grid[2 * pair] = static_cast<int>((value.x ^ (add0 * 255u)) + add0);
      grid[2 * pair + 1] = static_cast<int>((value.y ^ (add1 * 255u)) + add1);
    }
    local_scale = (aux >> 27) | 1;
    weight_scale = __half2float(w->d);
  }

  __device__ __forceinline__ float Dot(const block_q8_1* x, int iqs) const {
    int sum = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      sum = ggml_hip_dp4a(grid[i], get_int_b4(x[iqs / 2].qs, i), sum);
    // Preserve the ordered parent's rounding boundary, including fast-math.
    const float scaled8 = __low2float(x[iqs / 2].ds) * 0.125f;
    float scale;
    asm("v_mul_f32 %0, %1, %2" : "=v"(scale) : "v"(scaled8), "v"(weight_scale));
    return scale * static_cast<float>(sum * local_scale);
  }
};
} // namespace lie::hip_dot::iq2_ordered
#endif
