// SPDX-License-Identifier: MIT
// Original per-value ordered expert/shared FMA; balance the 512-value tail.
  static_assert(kThreads == 256);
  const std::uint32_t i = lie_hbp_main(threadIdx.x);
  const std::uint32_t tail_i = lie_hbp_tail(threadIdx.x);
  float4 lo{0.0F, 0.0F, 0.0F, 0.0F}, hi{0.0F, 0.0F, 0.0F, 0.0F};
  float2 tail{0.0F, 0.0F};
  const __half* rows =
      expert_out + static_cast<std::size_t>(t) * used * hidden;
  for (std::uint32_t s = 0; s < used; ++s) {
    const float wk = weights[t * used + s];
    const __half* p = rows + static_cast<std::size_t>(s) * hidden;
    float4 a, b;
    float2 c;
    if (aligned_experts) {
      const uint4 packed = *reinterpret_cast<const uint4*>(p + i);
      const float2 x = __half22float2(__builtin_bit_cast(__half2, packed.x));
      const float2 y = __half22float2(__builtin_bit_cast(__half2, packed.y));
      const float2 z = __half22float2(__builtin_bit_cast(__half2, packed.z));
      const float2 w = __half22float2(__builtin_bit_cast(__half2, packed.w));
      a = float4{x.x, x.y, y.x, y.y};
      b = float4{z.x, z.y, w.x, w.y};
      const std::uint32_t packed_tail =
          *reinterpret_cast<const std::uint32_t*>(p + tail_i);
      c = __half22float2(__builtin_bit_cast(__half2, packed_tail));
    } else {
      a = Load4(p + i);
      b = Load4(p + i + 4);
      c = float2{__half2float(p[tail_i]), __half2float(p[tail_i + 1])};
    }
    lo.x = __fmaf_rn(wk, a.x, lo.x);
    lo.y = __fmaf_rn(wk, a.y, lo.y);
    lo.z = __fmaf_rn(wk, a.z, lo.z);
    lo.w = __fmaf_rn(wk, a.w, lo.w);
    hi.x = __fmaf_rn(wk, b.x, hi.x);
    hi.y = __fmaf_rn(wk, b.y, hi.y);
    hi.z = __fmaf_rn(wk, b.z, hi.z);
    hi.w = __fmaf_rn(wk, b.w, hi.w);
    tail.x = __fmaf_rn(wk, c.x, tail.x);
    tail.y = __fmaf_rn(wk, c.y, tail.y);
  }
  const float* sh = shared_out + static_cast<std::size_t>(t) * hidden;
  const float4 a = *reinterpret_cast<const float4*>(sh + i);
  const float4 b = *reinterpret_cast<const float4*>(sh + i + 4);
  const float2 c = *reinterpret_cast<const float2*>(sh + tail_i);
  lo.x = __fmaf_rn(g, a.x, lo.x);
  lo.y = __fmaf_rn(g, a.y, lo.y);
  lo.z = __fmaf_rn(g, a.z, lo.z);
  lo.w = __fmaf_rn(g, a.w, lo.w);
  hi.x = __fmaf_rn(g, b.x, hi.x);
  hi.y = __fmaf_rn(g, b.y, hi.y);
  hi.z = __fmaf_rn(g, b.z, hi.z);
  hi.w = __fmaf_rn(g, b.w, hi.w);
  tail.x = __fmaf_rn(g, c.x, tail.x);
  tail.y = __fmaf_rn(g, c.y, tail.y);
  *reinterpret_cast<float4*>(moe + i) = lo;
  *reinterpret_cast<float4*>(moe + i + 4) = hi;
  *reinterpret_cast<float2*>(moe + tail_i) = tail;
