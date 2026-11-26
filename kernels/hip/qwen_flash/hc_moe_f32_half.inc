// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
  constexpr std::uint32_t kStreams = 4;
  constexpr std::uint32_t kMaxChunks = 10;  // 4 x 2560 / 4 / kThreads
  __shared__ float shared[kStreams][kThreads / 32];
  const std::uint32_t t = blockIdx.x;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  float w[kStreams];
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    float logit = 0.0f;
    for (std::uint32_t p = 0; p < inject_parts; ++p) {
      logit +=
          inject[(static_cast<std::size_t>(t) * kStreams + s) * inject_parts +
                 p];
    }
    w[s] = 2.0f * SigmoidF(logit / static_cast<float>(kStreams));
  }
  float* dst = res + static_cast<std::size_t>(t) * hc_dim;
#if defined(LIE_HC_Q4_FUSE_NEXT_INJECT)
  // The scale barrier retires the expert row before the odd streams use LDS.
  static_assert(kThreads == 256 && kMaxChunks == 10);
  __shared__ __attribute__((aligned(16))) float norm_row[5120];
  float* moe = norm_row;
  __shared__ float next_partial[3][kStreams][kThreads / 32];
#else
  __shared__ __attribute__((aligned(16))) float moe[2560];
#endif
  const float g = SigmoidF(gate[static_cast<std::size_t>(t) * gate_stride]);
  for (std::uint32_t i = threadIdx.x * 4; i < hidden; i += kThreads * 4) {
    float4 acc{0.0F, 0.0F, 0.0F, 0.0F};
    const float* rows =
        expert_out + static_cast<std::size_t>(t) * used * hidden + i;
    for (std::uint32_t s = 0; s < used; ++s) {
      const float wk = weights[t * used + s];
      const float4 value = Load4(rows + static_cast<std::size_t>(s) * hidden);
      // Keep the reference epilogue's rounded expert accumulation separate
      // from the residual update, despite fast-math across this fusion.
      acc.x = __fmaf_rn(wk, value.x, acc.x);
      acc.y = __fmaf_rn(wk, value.y, acc.y);
      acc.z = __fmaf_rn(wk, value.z, acc.z);
      acc.w = __fmaf_rn(wk, value.w, acc.w);
    }
    const float4 sh = *reinterpret_cast<const float4*>(
        shared_out + static_cast<std::size_t>(t) * hidden + i);
    acc.x = __fmaf_rn(g, sh.x, acc.x);
    acc.y = __fmaf_rn(g, sh.y, acc.y);
    acc.z = __fmaf_rn(g, sh.z, acc.z);
    acc.w = __fmaf_rn(g, sh.w, acc.w);
    *reinterpret_cast<float4*>(moe + i) = acc;
  }
  // All lanes finish the shared row before any stream reads it.
  __syncthreads();
  const float* src = moe;
  const std::uint32_t chunks = static_cast<std::uint32_t>(hc_dim / 4);
  float4 v[kMaxChunks];
  float ss[kStreams] = {0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t e = (c * kThreads + threadIdx.x) * 4;
    v[c] = float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (e < hc_dim) {
      const std::uint32_t s = e / hidden;
      const std::uint32_t i = e - (s * hidden);
      const float ws = w[s];
      float4 r = *reinterpret_cast<const float4*>(dst + e);
#if defined(LIE_HC_Q4_DEFER_RESIDUAL)
      const float4 prev = Load4(prior_out + static_cast<std::size_t>(t) * hidden + i);
      r = ApplyResidual4(r,prev,prior_weight[static_cast<std::size_t>(t)*4+s]);
#endif
      const float4 b = *reinterpret_cast<const float4*>(src + i);
      v[c] = float4{r.x + b.x * ws, r.y + b.y * ws, r.z + b.z * ws,
                    r.w + b.w * ws};
      *reinterpret_cast<float4*>(dst + e) = v[c];
      // Retain the measured F32 sum-of-squares contraction order.
      const float sq = __fmaf_rn(
          v[c].x, v[c].x,
          __fmaf_rn(v[c].z, v[c].z,
                    __fmaf_rn(v[c].y, v[c].y, __fmul_rn(v[c].w, v[c].w))));
#pragma unroll
      for (std::uint32_t k = 0; k < kStreams; ++k) {
        ss[k] += (k == s) ? sq : 0.0F;
      }
    }
  }
  if (gamma == nullptr) {
    return;
  }
  const std::uint32_t lane = threadIdx.x & 31u;
  const std::uint32_t wave = threadIdx.x >> 5u;
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    ss[k] = WaveSum(ss[k]);
    if (lane == 0) {
      shared[k][wave] = ss[k];
    }
  }
  __syncthreads();
  float scale[kStreams];
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total += shared[k][q];
    }
    scale[k] = rsqrtf(total / static_cast<float>(hidden) + eps);
  }
#if defined(LIE_HC_Q4_DEFER_NORM)
  if (threadIdx.x == 0) {
    *reinterpret_cast<float4*>(norm_scales + static_cast<std::size_t>(t) * kStreams) =
        float4{scale[0], scale[1], scale[2], scale[3]};
  }
#endif
#pragma unroll
  for (std::uint32_t c = 0; c < kMaxChunks; ++c) {
    const std::uint32_t e = (c * kThreads + threadIdx.x) * 4;
    // Every lane of the wave takes part in the block reductions below, so
    // lanes past the row carry zeros instead of leaving.
    float4 n{0.0F, 0.0F, 0.0F, 0.0F};
    if (e < hc_dim) {
      const std::uint32_t s = e / hidden;
      const float sc = scale[s];
      const float4 gm = *reinterpret_cast<const float4*>(gamma + e);
      n = float4{v[c].x * sc * gm.x, v[c].y * sc * gm.y, v[c].z * sc * gm.z,
                 v[c].w * sc * gm.w};
      // Anchor F32 rounding before conversion. Without this barrier
      // fast-math can emit a mixed FMA rounding directly into F16.
      asm("" : "+v"(n.x), "+v"(n.y), "+v"(n.z), "+v"(n.w));
#if !defined(LIE_HC_Q4_DEFER_NORM)
      *reinterpret_cast<float4*>(xn + static_cast<std::size_t>(t) * hc_dim + e) = n;
#endif
#if defined(LIE_HC_Q4_FUSE_NEXT_INJECT)
      if (s & 1u)
        *reinterpret_cast<float4*>(norm_row + lie_hmn_odd_offset(s, e % hidden)) = n;
      else
        v[c] = n;
#endif
      if (norm_half != nullptr) {
        __half* half = norm_half + (static_cast<std::size_t>(t) * hc_dim) + e;
        *reinterpret_cast<__half2*>(half) = __floats2half2_rn(n.x, n.y);
        *reinterpret_cast<__half2*>(half + 2) = __floats2half2_rn(n.z, n.w);
      }
    }
  }
#if defined(LIE_HC_Q4_FUSE_NEXT_INJECT)
#define LIE_HC_Q8_REGISTER_EVEN_PRIVATE 1
#include "hc_f32_inject_ordered.inc"
#undef LIE_HC_Q8_REGISTER_EVEN_PRIVATE
#endif
