// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Shared numerical body, intentionally included inside each device entry.
// The default preprocessor branch preserves the qualified kernel tokens.
  constexpr std::uint32_t kStreams = 4;
  constexpr std::uint32_t kMaxChunks = 10;  // 4 x 2560 / 4 / kThreads
  __shared__ float shared[kStreams][kThreads / 32];
#if LIE_HC_NEXT_INJECT
#if defined(LIE_HC_Q8_REGISTER_EVEN_PRIVATE) && LIE_HC_Q8_REGISTER_EVEN_PRIVATE
  static_assert(kThreads == 256 && kMaxChunks == 10);
  // Private hidden2560/four-stream instance. Even streams stay with their
  // original float4 producer; odd streams retain cross-wave LDS publication.
  __shared__ float norm_row[5120];
#else
  __shared__ float norm_row[10240];
#endif
  __shared__ float next_partial[3][kStreams][kThreads / 32];
#endif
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
  const float* src = block_out + static_cast<std::size_t>(t) * hidden;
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
      const float4 r = *reinterpret_cast<const float4*>(dst + e);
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
  if constexpr (kWaveScale) {
    // Existing CTA barrier has published all eight wave partials. Four lanes
    // in each wave retain the original ascending q sum, one stream each.
    // Broadcast after reconvergence; every lane executes every shuffle.
    float owned_scale = 0.0F;
    if (lane < kStreams) {
      float total = 0.0F;
      for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
        total += shared[lane][q];
      }
      owned_scale = rsqrtf(total / static_cast<float>(hidden) + eps);
    }
#pragma unroll
    for (std::uint32_t k = 0; k < kStreams; ++k) {
      scale[k] = __shfl(owned_scale, static_cast<int>(k), 32);
    }
  } else {
#pragma unroll
    for (std::uint32_t k = 0; k < kStreams; ++k) {
      float total = 0.0F;
      for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
        total += shared[k][q];
      }
      scale[k] = rsqrtf(total / static_cast<float>(hidden) + eps);
    }
  }
#if defined(LIE_HC_Q8_NORM_VIEW) && LIE_HC_Q8_NORM_VIEW
  if (threadIdx.x < 4) norm_scales[static_cast<std::size_t>(t)*4+threadIdx.x] = scale[threadIdx.x];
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
      float* out = xn + (static_cast<std::size_t>(t) * hc_dim) + e;
      // Anchor F32 rounding before conversion. Without this barrier
      // fast-math can emit a mixed FMA rounding directly into F16.
      asm("" : "+v"(n.x), "+v"(n.y), "+v"(n.z), "+v"(n.w));
#if defined(LIE_HC_Q8_NORM_VIEW) && LIE_HC_Q8_NORM_VIEW
      if constexpr (kMaterialize) *reinterpret_cast<float4*>(out) = n;
#else
      *reinterpret_cast<float4*>(out) = n;
#endif
#if LIE_HC_NEXT_INJECT
#if defined(LIE_HC_Q8_REGISTER_EVEN_PRIVATE) && LIE_HC_Q8_REGISTER_EVEN_PRIVATE
      if (s & 1u)
        *reinterpret_cast<float4*>(norm_row + lie_hmn_odd_offset(s, e % hidden)) = n;
      else
        v[c] = n;
#else
      *reinterpret_cast<float4*>(norm_row + e) = n;
#endif
#endif
      __half* half = norm_half + (static_cast<std::size_t>(t) * hc_dim) + e;
      *reinterpret_cast<__half2*>(half) = __floats2half2_rn(n.x, n.y);
      *reinterpret_cast<__half2*>(half + 2) = __floats2half2_rn(n.z, n.w);
    }
  }
#if LIE_HC_NEXT_INJECT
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

#endif
