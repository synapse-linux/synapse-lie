// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Private qualification variant. Both K16 chains publish before one barrier;
// consuming lanes retain the native rounded low+high sum before sigmoid.
    constexpr unsigned kHiddenTile = BM / 4;
    constexpr unsigned kStreamStride = kHiddenTile + 1;
    constexpr unsigned kPlane = 16 * kStreamStride;
    constexpr unsigned kChainPlane = 4 * kPlane;
    static_assert(2 * kChainPlane * sizeof(float) <= sizeof(s_lds));
    float* gates = reinterpret_cast<float*>(s_lds);
    const std::size_t hidden = m / 4;
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int token_group = 0; token_group < WN; ++token_group) {
        if (wave_tok == token_group) {
#pragma unroll
          for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
              const unsigned row =
                  (wave_row * kWaveRowTiles + i) * 16 + 2 * l + half_id;
              gates[chain * kChainPlane + (row % 4) * kPlane +
                    sub_lane * kStreamStride + row / 4] = acc[i][j][l];
            }
          }
        }
        __syncthreads();
        const unsigned token_in_tile = tid / (kHiddenTile / 4);
        const unsigned h_local = (tid % (kHiddenTile / 4)) * 4;
        const std::size_t token =
            t_block + (token_group * kWaveTokTiles + j) * 16 + token_in_tile;
        const std::size_t h = r_block / 4 + h_local;
        if (token_in_tile < 16 && token < batch) {
          float4 value{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
          for (unsigned stream = 0; stream < 4; ++stream) {
            const float* g = gates + stream * kPlane +
                             token_in_tile * kStreamStride + h_local;
            float4 v;
#if defined(LIE_HC_Q8_NORM_VIEW) && LIE_HC_Q8_NORM_VIEW
            // Reconstruct the same two rounded F32 multiplications as the
            // selected view consumer; the omitted materialized row is stale.
            v = NormViewLoad4(xn + token * m + stream * hidden + h,
                norm_gamma + stream * hidden + h, norm_scales[token * 4 + stream]);
#else
            if constexpr (kDeferredNorm) {
              v = lie::qwen_hip::hc::LoadDeferredHcNorm(
                  xn, norm_scales, norm_gamma, token, stream, hidden, h);
            } else {
              v = Load4(xn + token * m + stream * hidden + h);
            }
#endif
            const float g0 = __fadd_rn(g[0], g[kChainPlane]);
            const float g1 = __fadd_rn(g[1], g[kChainPlane + 1]);
            const float g2 = __fadd_rn(g[2], g[kChainPlane + 2]);
            const float g3 = __fadd_rn(g[3], g[kChainPlane + 3]);
            value.x = __fmaf_rn(v.x, SigmoidF(g0), value.x);
            value.y = __fmaf_rn(v.y, SigmoidF(g1), value.y);
            value.z = __fmaf_rn(v.z, SigmoidF(g2), value.z);
            value.w = __fmaf_rn(v.w, SigmoidF(g3), value.w);
          }
          value.x *= 0.25F;
          value.y *= 0.25F;
          value.z *= 0.25F;
          value.w *= 0.25F;
          *reinterpret_cast<float4*>(y + token * hidden + h) = value;
          if (mixed_half != nullptr) {
            *reinterpret_cast<__half2*>(mixed_half + token * hidden + h) =
                __floats2half2_rn(value.x, value.y);
            *reinterpret_cast<__half2*>(mixed_half + token * hidden + h + 2) =
                __floats2half2_rn(value.z, value.w);
          }
          if (mixed_q8 != nullptr) {
            float max_abs = fmaxf(fmaxf(fabsf(value.x), fabsf(value.y)),
                                  fmaxf(fabsf(value.z), fabsf(value.w)));
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
              max_abs = fmaxf(max_abs, __shfl_xor(max_abs, off));
            }
            const float d = max_abs / 127.0F;
            const float id = d != 0.0F ? 1.0F / d : 0.0F;
            const auto q0 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.x * id))));
            const auto q1 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.y * id))));
            const auto q2 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.z * id))));
            const auto q3 = static_cast<unsigned>(static_cast<unsigned char>(
                static_cast<signed char>(roundf(value.w * id))));
            const unsigned pos = h % 32;
            auto* tile = Q8ActTile(mixed_q8, hidden / 32,
                                   token / kQ8ActTileTokens, h / 32);
            const std::size_t tl = token % kQ8ActTileTokens;
            *reinterpret_cast<unsigned*>(tile + (pos >> 4) * 256 + tl * 16 +
                                         (pos & 15)) =
                q0 | q1 << 8 | q2 << 16 | q3 << 24;
            if (pos == 0) {
              *reinterpret_cast<float*>(tile + kQ8ActScaleOffset +
                                        tl * sizeof(float)) = d;
            }
          }
        }
        // Retire every reader before either chain reuses the gate planes.
        __syncthreads();
      }
    }
    return;
