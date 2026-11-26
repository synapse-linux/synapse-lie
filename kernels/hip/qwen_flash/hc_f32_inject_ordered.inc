// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
  {
    // All normalized float4 values must be visible across the eight waves.
    __syncthreads();
#pragma unroll
    for (std::uint32_t part = 0; part < 3; ++part) {
      const std::uint32_t i = 4 * (part * kThreads + threadIdx.x);
#pragma unroll
      for (std::uint32_t o = 0; o < kStreams; ++o) {
        float dot = 0.0F;
        if (i < hidden) {
          const float* weights = next_w + o * hc_dim;
#if defined(LIE_HC_Q8_REGISTER_EVEN_PRIVATE) && LIE_HC_Q8_REGISTER_EVEN_PRIVATE
          const float4 v0 = v[lie_hmn_even_chunk(0, part)];
          const float4 v1 = *reinterpret_cast<const float4*>(
              norm_row + lie_hmn_odd_offset(1, i));
          const float4 v2 = v[lie_hmn_even_chunk(2, part)];
          const float4 v3 = *reinterpret_cast<const float4*>(
              norm_row + lie_hmn_odd_offset(3, i));
#else
          const float4 v0 = *reinterpret_cast<const float4*>(norm_row + i);
          const float4 v1 = *reinterpret_cast<const float4*>(norm_row + hidden + i);
          const float4 v2 = *reinterpret_cast<const float4*>(norm_row + 2 * hidden + i);
          const float4 v3 = *reinterpret_cast<const float4*>(norm_row + 3 * hidden + i);
#endif
          const float4 q0 = *reinterpret_cast<const float4*>(weights + i);
          const float4 q1 = *reinterpret_cast<const float4*>(weights + hidden + i);
          const float4 q2 = *reinterpret_cast<const float4*>(weights + 2 * hidden + i);
          const float4 q3 = *reinterpret_cast<const float4*>(weights + 3 * hidden + i);
          dot = lie::qwen_hip::hc_mix::HcInjectParentOrderedDot(
              v0,v1,v2,v3,q0,q1,q2,q3,o);
        }
        dot = WaveSum(dot);
        if (lane == 0) next_partial[part][o][wave] = dot;
      }
    }
    __syncthreads();
    if (threadIdx.x < kStreams) {
#pragma unroll
      for (std::uint32_t part = 0; part < 3; ++part) {
        float total = 0.0F;
        for (std::uint32_t w = 0; w < kThreads / 32; ++w)
          total += next_partial[part][threadIdx.x][w];
        next_inject[(static_cast<std::size_t>(t) * kStreams + threadIdx.x) * 3 + part] = total;
      }
    }
  }
