// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Private deferred-normalized/no-Q8 branch. Keep the low K16 chain in its
// owning wave; publish only the high chain. The host binding refuses Q8 output.
    static_assert(BM == 256 && BN == 128 && BK == 1 && WM == 4 && WN == 2 &&
                  kHcUpChains && kHalfWeights && kHcMix);
    constexpr unsigned kHiddenTile = BM / 4;
    constexpr unsigned kStreamStride = kHiddenTile + 1;
    constexpr unsigned kPlane = 16 * kStreamStride;
    static_assert(4 * kPlane * sizeof(float) <= sizeof(s_lds));
    float* gates = reinterpret_cast<float*>(s_lds);
    const std::size_t hidden = m / 4;
    (void)mixed_q8;
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int token_group = 0; token_group < WN; ++token_group) {
        if (chain == 1 && wave_tok == token_group) {
#pragma unroll
          for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
            for (int l = 0; l < 8; ++l) {
              const unsigned row =
                  (wave_row * kWaveRowTiles + i) * 16 + 2 * l + half_id;
              gates[(row % 4) * kPlane + sub_lane * kStreamStride + row / 4] =
                  acc[i][j][l];
            }
          }
        }
        // Publish every high chain, after the last matrix-stage reader.
        __syncthreads();
        if (chain == 0 && wave_tok == token_group) {
#pragma unroll
          for (unsigned i = 0; i < kWaveRowTiles; ++i) {
            v8f peer;
#pragma unroll
            for (unsigned l = 0; l < 8; ++l)
              peer[l] = __shfl_xor(acc[i][j][l], 16, 32);
            // All lanes execute the exchange before choosing the writer.
            if (static_cast<unsigned>(half_id) == lie_hcr_owner_half(i)) {
              const std::size_t token =
                  t_block + (token_group * kWaveTokTiles + j) * 16 + sub_lane;
              const unsigned h_local = wave_row * 16 + i * 4;
              const std::size_t h = r_block / 4 + h_local;
              if (token < batch) {
                float4 value{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
                for (unsigned stream = 0; stream < 4; ++stream) {
                  const v8f& low = (stream & 1u) == static_cast<unsigned>(half_id)
                                      ? acc[i][j] : peer;
                  const float4 high = *reinterpret_cast<const float4*>(
                      gates + stream * kPlane + sub_lane * kStreamStride + h_local);
                  const float4 gate{
                      __fadd_rn(low[lie_hcr_acc_index(stream, 0)], high.x),
                      __fadd_rn(low[lie_hcr_acc_index(stream, 1)], high.y),
                      __fadd_rn(low[lie_hcr_acc_index(stream, 2)], high.z),
                      __fadd_rn(low[lie_hcr_acc_index(stream, 3)], high.w)};
                  const float4 v = LoadDeferredHcNorm(xn, norm_scales, norm_gamma,
                                                     token, stream, hidden, h);
                  value.x = __fmaf_rn(v.x, SigmoidF(gate.x), value.x);
                  value.y = __fmaf_rn(v.y, SigmoidF(gate.y), value.y);
                  value.z = __fmaf_rn(v.z, SigmoidF(gate.z), value.z);
                  value.w = __fmaf_rn(v.w, SigmoidF(gate.w), value.w);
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
              }
            }
          }
        }
        // All low-wave consumers retire before a high wave reuses its planes.
        __syncthreads();
      }
    }
    return;
