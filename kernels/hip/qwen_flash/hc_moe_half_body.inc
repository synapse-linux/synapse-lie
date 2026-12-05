// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Shared native body; optional next-injection specialization.
#if defined(LIE_HC_MOE_REGISTER_EVEN_PRIVATE) && !defined(LIE_HC_MOE_NEXT_INJECT)
#error "Register-even delivery requires the next-injection contract"
#endif
  constexpr std::uint32_t kStreams = 4;
  constexpr std::uint32_t kMaxChunks = 10;  // 4 x 2560 / 4 / kThreads
#if defined(LIE_HC_MOE_RUNTIME_NORM_WIDTH)
  // A constant index width must not fold the native normalization reciprocal.
  const std::uint32_t norm_hidden = LIE_HC_MOE_RUNTIME_NORM_WIDTH;
#else
  const std::uint32_t norm_hidden = hidden;
#endif
  __shared__ float shared[kStreams][kThreads / 32];
  const std::uint32_t t = blockIdx.x;
  const std::size_t hc_dim = static_cast<std::size_t>(kStreams) * hidden;
#ifdef LIE_HC_MOE_STAGE_MARK
  LIE_HC_MOE_STAGE_MARK(0);
#endif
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
#if defined(LIE_HC_MOE_NEXT_INJECT)
  // The existing norm-reduction barrier retires every read of the MoE row.
  // Reuse that storage for the full normalized row only after that barrier.
#if defined(LIE_HC_MOE_REGISTER_EVEN_PRIVATE)
  // Private hidden2560/256-thread experiment: only streams 1 and 3 need
  // cross-thread delivery. Streams 0 and 2 retain their values in v[].
  __shared__ __attribute__((aligned(16))) float moe[5120];
#else
  __shared__ __attribute__((aligned(16))) float moe[10240];
#endif
  __shared__ float next_partial[3][4][8];
#else
  __shared__ __attribute__((aligned(16))) float moe[2560];
#endif
  const float g = SigmoidF(gate[static_cast<std::size_t>(t) * gate_stride]);
  // SPDX-License-Identifier: MIT
  // hidden2560 and eight-value ownership preserve all per-value FMA chains.
  const bool aligned_experts =
      reinterpret_cast<std::uintptr_t>(expert_out) % 16 == 0;
#if defined(LIE_HC_MOE_BALANCED_PREPARE)
#include "hc_moe_balanced_prepare.inc"
#else
  for (std::uint32_t i = threadIdx.x * 8; i < hidden; i += kThreads * 8) {
    float4 lo{0.0F, 0.0F, 0.0F, 0.0F}, hi{0.0F, 0.0F, 0.0F, 0.0F};
    const __half* rows =
        expert_out + static_cast<std::size_t>(t) * used * hidden + i;
    for (std::uint32_t s = 0; s < used; ++s) {
      const float wk = weights[t * used + s];
      const __half* p = rows + static_cast<std::size_t>(s) * hidden;
      float4 a, b;
      if (aligned_experts) {
        const uint4 packed = *reinterpret_cast<const uint4*>(p);
        const float2 x = __half22float2(__builtin_bit_cast(__half2, packed.x));
        const float2 y = __half22float2(__builtin_bit_cast(__half2, packed.y));
        const float2 z = __half22float2(__builtin_bit_cast(__half2, packed.z));
        const float2 w = __half22float2(__builtin_bit_cast(__half2, packed.w));
        a = float4{x.x, x.y, y.x, y.y};
        b = float4{z.x, z.y, w.x, w.y};
      } else {
        a = Load4(p);
        b = Load4(p + 4);
      }
      lo.x = __fmaf_rn(wk, a.x, lo.x);
      lo.y = __fmaf_rn(wk, a.y, lo.y);
      lo.z = __fmaf_rn(wk, a.z, lo.z);
      lo.w = __fmaf_rn(wk, a.w, lo.w);
      hi.x = __fmaf_rn(wk, b.x, hi.x);
      hi.y = __fmaf_rn(wk, b.y, hi.y);
      hi.z = __fmaf_rn(wk, b.z, hi.z);
      hi.w = __fmaf_rn(wk, b.w, hi.w);
    }
    const float* sh = shared_out + static_cast<std::size_t>(t) * hidden + i;
    const float4 a = *reinterpret_cast<const float4*>(sh);
    const float4 b = *reinterpret_cast<const float4*>(sh + 4);
    lo.x = __fmaf_rn(g, a.x, lo.x);
    lo.y = __fmaf_rn(g, a.y, lo.y);
    lo.z = __fmaf_rn(g, a.z, lo.z);
    lo.w = __fmaf_rn(g, a.w, lo.w);
    hi.x = __fmaf_rn(g, b.x, hi.x);
    hi.y = __fmaf_rn(g, b.y, hi.y);
    hi.z = __fmaf_rn(g, b.z, hi.z);
    hi.w = __fmaf_rn(g, b.w, hi.w);
    *reinterpret_cast<float4*>(moe + i) = lo;
    *reinterpret_cast<float4*>(moe + i + 4) = hi;
#if defined(LIE_HC_MOE_RESIDUAL_RESUME)
    // Each dimension has one producer in this loop. These 2560 words
    // are free until the original normalization path stages odd rows.
    const float* prior_row = prior_out + static_cast<std::size_t>(t) * hidden + i;
    *reinterpret_cast<float4*>(moe + hidden + i) = Load4(prior_row);
    *reinterpret_cast<float4*>(moe + hidden + i + 4) = Load4(prior_row + 4);
#endif
  }
#endif
  // All lanes finish the shared row before any stream reads it.
  __syncthreads();
#ifdef LIE_HC_MOE_STAGE_MARK
  LIE_HC_MOE_STAGE_MARK(1);
#endif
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
#if defined(LIE_HC_MOE_RESIDUAL_RESUME)
      const float4 r = ApplyResidual4(Load4(dst + e), Load4(moe + hidden + i),
                                         prior_weights[static_cast<std::size_t>(t) * kStreams + s]);
#else
      const float4 r = *reinterpret_cast<const float4*>(dst + e);
#endif
      const float4 b = *reinterpret_cast<const float4*>(src + i);
      v[c] = float4{r.x + b.x * ws, r.y + b.y * ws, r.z + b.z * ws,
                    r.w + b.w * ws};
      *reinterpret_cast<float4*>(dst + e) = v[c];
      // Retain the measured F32 sum-of-squares contraction order.
      float sq = __fmaf_rn(
          v[c].x, v[c].x,
          __fmaf_rn(v[c].z, v[c].z,
                    __fmaf_rn(v[c].y, v[c].y, __fmul_rn(v[c].w, v[c].w))));
#if defined(LIE_HC_MOE_RUNTIME_NORM_WIDTH)
      // Fixed indexing exposes the final streams to fast-math reassociation.
      // Preserve the native square-sum rounding before adding the next chunk.
      asm("" : "+v"(sq));
#endif
#pragma unroll
      for (std::uint32_t k = 0; k < kStreams; ++k) {
        ss[k] += (k == s) ? sq : 0.0F;
#if defined(LIE_HC_MOE_RUNTIME_NORM_WIDTH)
        asm("" : "+v"(ss[k]));
#endif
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
#ifdef LIE_HC_MOE_STAGE_MARK
  LIE_HC_MOE_STAGE_MARK(2);
#endif
#if defined(LIE_HC_MOE_WAVE_SCALE_PRIVATE) && LIE_HC_MOE_WAVE_SCALE_PRIVATE
#if !defined(LIE_HC_MOE_REGISTER_EVEN_PRIVATE) || !defined(LIE_HC_MOE_NEXT_INJECT)
#error "MoE wave-scale qualification requires the selected register-even body"
#endif
#define LIE_HC_NORM_WIDTH norm_hidden
#include "hc_wave_scale.inc"
#undef LIE_HC_NORM_WIDTH
#else
#pragma unroll
  for (std::uint32_t k = 0; k < kStreams; ++k) {
    float total = 0.0F;
    for (std::uint32_t q = 0; q < kThreads / 32; ++q) {
      total += shared[k][q];
    }
    scale[k] = rsqrtf(total / static_cast<float>(norm_hidden) + eps);
  }
#endif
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
#if defined(LIE_HC_MOE_NEXT_INJECT)
      float4 ng{__fmul_rn(sc,gm.x),__fmul_rn(sc,gm.y),
                __fmul_rn(sc,gm.z),__fmul_rn(sc,gm.w)};
      asm("" : "+v"(ng.x), "+v"(ng.y), "+v"(ng.z), "+v"(ng.w));
      n = float4{__fmul_rn(v[c].x,ng.x),__fmul_rn(v[c].y,ng.y),
                 __fmul_rn(v[c].z,ng.z),__fmul_rn(v[c].w,ng.w)};
      asm("" : "+v"(n.x), "+v"(n.y), "+v"(n.z), "+v"(n.w));
      // The selected deferred injection compiles scale*residual, then gamma.
      // Its rounded value is not interchangeable with the half producer's
      // normalization. Reuse the loaded operands, preserving both boundaries.
      float4 ni{__fmul_rn(v[c].x,sc),__fmul_rn(v[c].y,sc),
                __fmul_rn(v[c].z,sc),__fmul_rn(v[c].w,sc)};
      asm("" : "+v"(ni.x), "+v"(ni.y), "+v"(ni.z), "+v"(ni.w));
      ni = float4{__fmul_rn(ni.x,gm.x),__fmul_rn(ni.y,gm.y),
                  __fmul_rn(ni.z,gm.z),__fmul_rn(ni.w,gm.w)};
      asm("" : "+v"(ni.x), "+v"(ni.y), "+v"(ni.z), "+v"(ni.w));
#if defined(LIE_HC_MOE_REGISTER_EVEN_PRIVATE)
      if (s & 1u) {
        const unsigned i = e - s * hidden;
        *reinterpret_cast<float4*>(moe + lie_hmn_odd_offset(s, i)) = ni;
      }
      // Both original rounded values are already formed. Only the F32
      // injection value survives here; the half publication still uses n.
      v[c] = ni;
#else
      *reinterpret_cast<float4*>(moe + e) = ni;
#endif
#else
      n = DeferredHcNormValue(v[c], sc, gm);
#endif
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
#if defined(LIE_HC_MOE_NEXT_INJECT)
  __syncthreads();
#ifdef LIE_HC_MOE_STAGE_MARK
  LIE_HC_MOE_STAGE_MARK(3);
#endif
  // Match the three native injection CTAs: same lane-to-dimension map,
  // native stream/component dot order, WaveSum and ascending wave fold.
#pragma unroll
  for (unsigned part = 0; part < 3; ++part) {
    const unsigned i = (part * kThreads + threadIdx.x) * 4;
    float4 norm[4];
#if defined(LIE_HC_MOE_REGISTER_EVEN_PRIVATE)
    if (i < hidden) {
      // hidden/4 == 640: stream2 starts exactly five 256-thread chunks
      // after stream0. Odd streams have a 128-thread ownership offset.
      norm[0] = v[lie_hmn_even_chunk(0, part)];
      norm[1] = Load4(moe + lie_hmn_odd_offset(1, i));
      norm[2] = v[lie_hmn_even_chunk(2, part)];
      norm[3] = Load4(moe + lie_hmn_odd_offset(3, i));
    } else {
#pragma unroll
      for (unsigned s = 0; s < 4; ++s)
        norm[s] = float4{0.0f, 0.0f, 0.0f, 0.0f};
    }
#else
#pragma unroll
    for (unsigned s = 0; s < 4; ++s)
      norm[s] = i < hidden ? Load4(moe + s * hidden + i)
                          : float4{0.0f, 0.0f, 0.0f, 0.0f};
#endif
#pragma unroll
    for (unsigned o = 0; o < 4; ++o) {
      const float* w = next_inject_w + std::size_t(o) * hc_dim;
      float dot = 0.0f;
      if (i < hidden) {
#pragma unroll
        for (unsigned s = 0; s < 4; ++s) {
          const float4 q = Load4(w + s * hidden + i);
          // The retained parent ISA starts with y, fuses x, then z/w.
          // All subsequent streams retain ascending x/y/z/w FMAs.
          if (s == 0) {
            dot = __fmul_rn(q.y,norm[s].y);
            dot = __fmaf_rn(q.x,norm[s].x,dot);
          } else {
            dot = __fmaf_rn(q.x,norm[s].x,dot);
            dot = __fmaf_rn(q.y,norm[s].y,dot);
          }
          dot = __fmaf_rn(q.z,norm[s].z,dot);
          dot = __fmaf_rn(q.w,norm[s].w,dot);
        }
      }
      dot = WaveSum(dot);
      if (lane == 0) next_partial[part][o][wave] = dot;
    }
  }
  __syncthreads();
#ifdef LIE_HC_MOE_STAGE_MARK
  LIE_HC_MOE_STAGE_MARK(4);
#endif
  if (threadIdx.x < 4) {
#pragma unroll
    for (unsigned part = 0; part < 3; ++part) {
      float total = 0.0f;
      for (unsigned w = 0; w < 8; ++w)
        total += next_partial[part][threadIdx.x][w];
      next_inject[(std::size_t(t) * 4 + threadIdx.x) * 3 + part] = total;
    }
  }
#ifdef LIE_HC_MOE_STAGE_MARK
  LIE_HC_MOE_STAGE_MARK(5);
#endif
#endif
