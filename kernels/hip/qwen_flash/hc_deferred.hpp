// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#ifndef LIE_HIP_QWEN_HC_DEFERRED_HPP
#define LIE_HIP_QWEN_HC_DEFERRED_HPP
#include "hc_combine.hpp"
#include "hc_norm.hpp"
namespace lie::qwen_hip::hc {
__global__ void HcCombineMoeDeferredNormKernel(
    float* res, const float* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, float* norm_scales, std::uint32_t hidden, float eps,
    __half* norm_half) {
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
  __shared__ __attribute__((aligned(16))) float moe[2560];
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
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total += shared[k][q];
    }
    scale[k] = rsqrtf(total / static_cast<float>(hidden) + eps);
  }
  if (threadIdx.x == 0) {
    *reinterpret_cast<float4*>(norm_scales + std::size_t(t) * 4) =
        float4{scale[0], scale[1], scale[2], scale[3]};
  }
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
      n = DeferredHcNormValue(v[c], sc, gm);
      // Anchor F32 rounding before conversion. Without this barrier
      // fast-math can emit a mixed FMA rounding directly into F16.
      asm("" : "+v"(n.x), "+v"(n.y), "+v"(n.z), "+v"(n.w));
      if (norm_half != nullptr) {
        __half* half = norm_half + (static_cast<std::size_t>(t) * hc_dim) + e;
        *reinterpret_cast<__half2*>(half) = __floats2half2_rn(n.x, n.y);
        *reinterpret_cast<__half2*>(half + 2) = __floats2half2_rn(n.z, n.w);
      }
    }
  }
}

__global__ void ReconstructHcNormKernel(const float* residual,
                                        const float* scales, const float* gamma,
                                        float* out, std::size_t count) {
  const std::size_t i =
      (std::size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
  if (i >= count)
    return;
  constexpr std::size_t hidden = 2560;
  const std::size_t token = i / (hidden * 4);
  const unsigned stream = (i / hidden) % 4;
  const std::size_t h = i % hidden;
  *reinterpret_cast<float4*>(out + i) =
      LoadDeferredHcNorm(residual, scales, gamma, token, stream, hidden, h);
}

template<typename XnT, bool kMix = true>
__global__ void HcInjectDeferredNormKernel(const XnT* xn, const float* gate,
                                           const float* inject_w, float* mixed,
                                           float* inject, std::uint32_t hidden,
                                           const float* norm_scales,
                                           const float* norm_gamma) {
  static_assert(!kMix && std::is_same_v<XnT, float>);
  constexpr std::uint32_t kStreams = 4;
  const std::uint32_t t = blockIdx.x;
  const std::uint32_t i = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
  const XnT* x = xn + static_cast<std::size_t>(t) * hc_dim;
  float4 v[kStreams];
  float4 acc{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
  for (std::uint32_t s = 0; s < kStreams; ++s) {
    const std::size_t idx = static_cast<std::size_t>(s) * hidden + i;
    v[s] = i < hidden ? LoadDeferredHcNorm(xn, norm_scales, norm_gamma, t, s,
                                           hidden, i)
                      : float4{0.0F, 0.0F, 0.0F, 0.0F};
    if (kMix && i < hidden) {
      const float4 g = *reinterpret_cast<const float4*>(
          gate + static_cast<std::size_t>(t) * hc_dim + idx);
      acc.x += v[s].x * SigmoidF(g.x);
      acc.y += v[s].y * SigmoidF(g.y);
      acc.z += v[s].z * SigmoidF(g.z);
      acc.w += v[s].w * SigmoidF(g.w);
    }
  }
  if (kMix && i < hidden) {
    constexpr float kInvStreams = 1.0F / static_cast<float>(kStreams);
    acc.x *= kInvStreams;
    acc.y *= kInvStreams;
    acc.z *= kInvStreams;
    acc.w *= kInvStreams;
    *reinterpret_cast<float4*>(mixed + static_cast<std::size_t>(t) * hidden +
                               i) = acc;
  }
  if (inject_w == nullptr) {
    return;
  }
  __shared__ float partial[kStreams][kThreads / 32];
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t wave = threadIdx.x / warpSize;
#pragma unroll
  for (std::uint32_t o = 0; o < kStreams; ++o) {
    const float* w = inject_w + static_cast<std::size_t>(o) * hc_dim;
    float dot = 0.0F;
    if (i < hidden) {
#pragma unroll
      for (std::uint32_t s = 0; s < kStreams; ++s) {
        const float4 q = *reinterpret_cast<const float4*>(
            w + static_cast<std::size_t>(s) * hidden + i);
        dot += q.x * v[s].x;
        dot += q.y * v[s].y;
        dot += q.z * v[s].z;
        dot += q.w * v[s].w;
      }
    }
    dot = WaveSum(dot);
    if (lane == 0) {
      partial[o][wave] = dot;
    }
  }
  __syncthreads();
  if (threadIdx.x < kStreams) {
    float total = 0.0F;
    for (std::uint32_t w = 0; w < blockDim.x / warpSize; ++w) {
      total += partial[threadIdx.x][w];
    }
    inject[(static_cast<std::size_t>(t) * kStreams + threadIdx.x) * gridDim.y +
           blockIdx.y] = total;
  }
}

#if defined(LIE_QUALIFY_HC_DEFERRED_BM128)
#error "Private HC tile selection must not alter the native translation unit"
#endif
#if defined(LIE_QUALIFY_HC_LOCAL_CHAINS)
#error "Private HC local chains must not alter the native translation unit"
#endif
#if defined(LIE_QUALIFY_HC_NATIVE_CHAINS)
#error "Private native-footprint HC chains must not alter the native translation unit"
#endif
#if defined(LIE_QUALIFY_HC_REGISTER_EPILOGUE)
#error "Private HC register epilogue must not alter the native translation unit"
#endif
__launch_bounds__(512) __global__ void HcMixDeferredNormKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::size_t batch, std::size_t m, std::size_t k,
    const float* xn, __half* mixed_half, void* mixed_q8,
    const float* norm_scales, const float* norm_gamma) {
#include "hc_mix_deferred_body.inc"
}


__global__ void HcCombineMoeHalfDeferredNormKernel(
    float* res, const __half* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, float* norm_scales, std::uint32_t hidden, float eps,
    __half* norm_half) {
#include "hc_moe_half_body.inc"
}

__global__ void HcMoeHalfNextInjectKernel(
    float* res, const __half* expert_out, const float* weights,
    const float* shared_out, const float* gate, std::uint32_t gate_stride,
    std::uint32_t used, const float* inject, std::uint32_t inject_parts,
    const float* gamma, float* norm_scales, std::uint32_t hidden, float eps,
    __half* norm_half, const float* next_inject_w, float* next_inject) {
#define LIE_HC_MOE_NEXT_INJECT 1
#include "hc_moe_half_body.inc"
#undef LIE_HC_MOE_NEXT_INJECT
}

}
#endif
