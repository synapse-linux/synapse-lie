// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Same per-wave RMS, gate and publication arithmetic for global/LDS sources.
  const std::uint32_t per_lane = d / warpSize;
  float v[d / 32];
  float ss = 0.0f;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    v[r] = src[r * warpSize + lane];
    ss += v[r] * v[r];
  }
  const float scale = rsqrtf(WaveSum(ss) / static_cast<float>(d) + eps);
  if (out_q8 == nullptr) {
#pragma unroll
    for (std::uint32_t r = 0; r < per_lane; ++r) {
      const std::uint32_t i = r * warpSize + lane;
#if defined(LIE_GDN_FULL_HEAD) && LIE_GDN_FULL_HEAD
      // Preserve the qualified global epilogue's multiply tree. Inlining into
      // the recurrence otherwise lets fast-math multiply norm before scale.
      // __fmul_rn is itself reassociated under the provider's fast-math flags.
      // Explicit F32 leaves retain the existing machine-order round points.
      float normalized, weighted;
      asm volatile("v_mul_f32 %0, %1, %2" : "=v"(normalized)
                   : "v"(v[r]), "v"(scale));
#ifdef LIE_GDN_PREFILL_PANEL16
      const float weight = norm_lane[r];
#else
      const float weight = norm_w[i];
#endif
      asm volatile("v_mul_f32 %0, %1, %2" : "=v"(weighted)
                   : "v"(normalized), "v"(weight));
      const float value = weighted * SigmoidF(zrow[i]);
#else
      const float value = v[r] * scale * norm_w[i] * SigmoidF(zrow[i]);
#endif
      if (out_half != nullptr)
#ifdef LIE_GDN_PREFILL_PANEL16
        out_half[((static_cast<std::size_t>(t) / PanelTokens * v_heads * d / 32 +
                  h * d / 32 + r) * PanelTokens + t % PanelTokens) * 32 + lane] =
            __float2half_rn(value);
#else
        out_half[row * d + i] = __float2half_rn(value);
#endif
      else
        out[row * d + i] = value;
    }
    return;
  }
  const std::size_t tok = row / v_heads;
  const std::size_t head = row % v_heads;
  const std::size_t num_blocks = (static_cast<std::size_t>(v_heads) * d) / 32;
  const std::size_t tl = tok % kQ8ActTileTokens;
#pragma unroll
  for (std::uint32_t r = 0; r < per_lane; ++r) {
    const std::uint32_t i = r * warpSize + lane;
    const float n = v[r] * scale * norm_w[i] * SigmoidF(zrow[i]);
    float max_abs = fabsf(n);
    for (int off = 16; off > 0; off >>= 1) {
      max_abs = fmaxf(max_abs, __shfl_xor(max_abs, off));
    }
    const float dq = max_abs / 127.0F;
    const float id = (dq != 0.0F) ? (1.0F / dq) : 0.0F;
    const auto q = static_cast<std::int8_t>(roundf(n * id));
    const std::size_t kb = ((head * d) + (r * warpSize)) / 32;
    std::int8_t* tile =
        Q8ActTile(out_q8, num_blocks, tok / kQ8ActTileTokens, kb);
    tile[((lane >> 4u) * 256) + (tl * 16) + (lane & 15u)] = q;
    if (lane == 0) {
      *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                (tl * sizeof(float))) = dq;
    }
  }
