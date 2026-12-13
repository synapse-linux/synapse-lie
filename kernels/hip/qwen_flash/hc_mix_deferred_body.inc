// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Exact shared native HC deferred body; caller binds pointers and m/k/batch.
#if defined(LIE_QUALIFY_HC_NATIVE_CHAINS)
#if LIE_QUALIFY_HC_NATIVE_CHAINS < 1 || LIE_QUALIFY_HC_NATIVE_CHAINS > 3 || defined(LIE_QUALIFY_HC_LOCAL_CHAINS) || defined(LIE_QUALIFY_HC_DEFERRED_BM128) || defined(LIE_QUALIFY_HC_REGISTER_EPILOGUE)
#error "Unsupported private native-footprint HC chain qualification"
#endif
#endif
#if defined(LIE_QUALIFY_HC_LOCAL_CHAINS)
#if (LIE_QUALIFY_HC_LOCAL_CHAINS != 1 && LIE_QUALIFY_HC_LOCAL_CHAINS != 2) || defined(LIE_QUALIFY_HC_DEFERRED_BM128) || defined(LIE_QUALIFY_HC_REGISTER_EPILOGUE)
#error "Unsupported private HC local-chain qualification"
#endif
#endif
#if defined(LIE_QUALIFY_HC_REGISTER_EPILOGUE)
#if LIE_QUALIFY_HC_REGISTER_EPILOGUE != 1 || defined(LIE_QUALIFY_HC_DEFERRED_BM128)
#error "Unsupported private HC register epilogue qualification"
#endif
#endif
#if defined(LIE_QUALIFY_HC_NATIVE_CHAINS)
  constexpr int BM = 256, BN = 128, BK = 1, kRowGroup = 8;
  constexpr int WM = LIE_QUALIFY_HC_NATIVE_CHAINS == 1 ? 16 :
                     LIE_QUALIFY_HC_NATIVE_CHAINS == 2 ? 8 : 4;
  constexpr int WN = 16 / WM;
#elif defined(LIE_QUALIFY_HC_LOCAL_CHAINS)
  constexpr int BM = 128, BN = 64, BK = 1, WM = 4, WN = 2, kRowGroup = 8;
#elif defined(LIE_QUALIFY_HC_DEFERRED_BM128)
#if LIE_QUALIFY_HC_DEFERRED_BM128 != 1
#error "Unsupported private HC tile qualification"
#endif
  constexpr int BM = 128, BN = 128, BK = 1, WM = 4, WN = 2, kRowGroup = 8;
#else
  constexpr int BM = 256, BN = 128, BK = 1, WM = 4, WN = 2, kRowGroup = 8;
#endif
  constexpr bool kHcMix = true, kSsmConv = false, kAttention = false,
                 kHalfWeights = true,
#if defined(LIE_QUALIFY_HC_NATIVE_CHAINS)
                 kHcUpChains = false;
#elif defined(LIE_QUALIFY_HC_LOCAL_CHAINS)
                 kHcUpChains = LIE_QUALIFY_HC_LOCAL_CHAINS == 2;
#else
                 kHcUpChains = true;
#endif
#if defined(LIE_QUALIFY_HC_NATIVE_CHAINS)
  static_assert(WM * WN == 16 && !kHcUpChains &&
                (BM/16/WM)*(BN/16/WN)*8*2 == 128);
#else
  static_assert(WM * WN == 8, "256 threads is 8 waves");
#endif
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;
  // Weight and activation K blocks staged per thread; a unit past the
  // stage's block count is idle.
#if defined(LIE_QUALIFY_HC_LOCAL_CHAINS)
  static_assert(kHalfWeights && kHcMix && BM==128 && BN==64 &&
                BK==1 && WM==4 && WN==2 && kRowGroup==8);
#elif defined(LIE_QUALIFY_HC_DEFERRED_BM128)
  static_assert(kHcUpChains && kHalfWeights && kHcMix && BM==128 && BN==128 &&
                BK==1 && WM==4 && WN==2 && kRowGroup==8);
#else
  static_assert(!kHcUpChains ||
                (kHalfWeights && kHcMix && BM == 256 && BN == 128));
#endif
#if defined(LIE_QUALIFY_HC_NATIVE_CHAINS)
  constexpr int kBlockThreads = 512;
#else
  constexpr int kBlockThreads = kHcUpChains ? 512 : 256;
#endif
  constexpr int kAUnits = BM * BK;
  constexpr int kBUnits = BN * BK;
  constexpr int kAPer = (kAUnits + kBlockThreads - 1) / kBlockThreads;
  constexpr int kBPer = (kBUnits + kBlockThreads - 1) / kBlockThreads;

  // One K block of one row or token is four 16-byte chunks; the chunks of
  // nearby rows are permuted so a fragment read (one row per lane, 64-byte
  // stride) covers all bank groups.
  constexpr int kLdsChunks = BK * (BM + BN) * 4;
  constexpr int kTransposeChunks = 8 * 16 * 36 * sizeof(float) / sizeof(uint4);
  constexpr int kLdsStorage =
      kLdsChunks < kTransposeChunks ? kTransposeChunks : kLdsChunks;
  static_assert(kLdsStorage * 16 >= 8 * 512 * 4, "epilogue transposes 16 KB");
  __shared__ __attribute__((aligned(16))) uint4 s_lds[kLdsStorage];
  auto* s_a = reinterpret_cast<uint4(*)[BM][4]>(s_lds);
  auto* s_b = reinterpret_cast<uint4(*)[BN][4]>(s_lds + (BK * BM * 4));
  const auto swizzle = [](int row, int c) { return c ^ ((row >> 1) & 3); };

  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const auto* w_bytes = static_cast<const std::uint8_t*>(w);

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = (tid >> 5) / (kHcUpChains ? 2 : 1);
  const int chain = (tid >> 5) & 1;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;
  // Group row tiles for the narrow HC up projection. The tile grid's row
  // count is divisible by kRowGroup; every dot product keeps its K order.
  const unsigned row_group = blockIdx.y / kRowGroup;
  const unsigned within = (blockIdx.y % kRowGroup) * gridDim.x + blockIdx.x;
  const int r_block = (row_group * kRowGroup + within % kRowGroup) * BM;
  const int t_block = (within / kRowGroup) * BN;

  // Weight fetch unit p of a thread: row (p * 256 + tid) / BK, K block
  // (p * 256 + tid) % BK of the stage; rows past m read the last row with
  // a zero scale.
  const std::uint8_t* a_ptr[kAPer];
  bool a_live[kAPer];
#pragma unroll
  for (int p = 0; p < kAPer; ++p) {
    const int idx = (p * kBlockThreads) + tid;
    const int r = r_block + (idx / BK);
    a_live[p] = idx < kAUnits && r < m_i;
    // Interleave the four gate streams within the tile, without repacking
    // weights. Each group of four rows produces one mixed hidden element.
    const int weight_row = kHcMix ? (r % 4) * (m_i / 4) + r / 4 : r;
    a_ptr[p] = w_bytes +
               static_cast<std::size_t>(a_live[p] ? weight_row : (m_i - 1)) *
                   static_cast<std::size_t>(num_kb) * (kHalfWeights ? 64 : 34);
  }
  const __half* b_ptr[kBPer];
#pragma unroll
  for (int p = 0; p < kBPer; ++p) {
    const int idx = (p * kBlockThreads) + tid;
    const int t = t_block + (idx / BK);
    b_ptr[p] = idx < kBUnits && t < static_cast<int>(batch)
                   ? x + (static_cast<std::size_t>(t) * k)
                   : nullptr;
  }
  uint4 a_codes[kAPer][2];
  uint4 a_half[kHalfWeights ? kAPer : 1][4];
  std::uint32_t a_d[kAPer];
  uint4 b_data[kBPer][4];

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int kb = kb0 + (((p * kBlockThreads) + tid) % BK);
      const bool live = a_live[p] && kb < num_kb;
      if constexpr (kHalfWeights) {
        const auto* src = reinterpret_cast<const uint4*>(
            a_ptr[p] + static_cast<std::size_t>(kb) * 64);
#pragma unroll
        for (int c = 0; c < 4; ++c)
          a_half[p][c] = live ? src[c] : make_uint4(0u, 0u, 0u, 0u);
      } else {
        const std::uint8_t* blk =
            a_ptr[p] +
            (static_cast<std::size_t>(live ? kb : (num_kb - 1)) * 34);
        a_d[p] = live ? *reinterpret_cast<const std::uint16_t*>(blk) : 0U;
        __builtin_memcpy(&a_codes[p][0], blk + 2, 16);
        __builtin_memcpy(&a_codes[p][1], blk + 18, 16);
      }
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int kb = kb0 + (((p * kBlockThreads) + tid) % BK);
      if (b_ptr[p] != nullptr && kb < num_kb) {
        const auto* src = reinterpret_cast<const uint4*>(b_ptr[p] + (kb * 32));
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = src[c];
        }
      } else {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          b_data[p][c] = make_uint4(0u, 0u, 0u, 0u);
        }
      }
    }
  };

  const __half2 magic = __floats2half2_rn(-1152.0F, -1152.0F);
  const __half2 zero2 = __floats2half2_rn(0.0F, 0.0F);
  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int idx = (p * kBlockThreads) + tid;
      if (idx >= kAUnits) {
        break;
      }
      const int row = idx / BK;
      const int kk = idx % BK;
      if constexpr (kHalfWeights) {
#pragma unroll
        for (int c = 0; c < 4; ++c)
          s_a[kk][row][swizzle(row, c)] = a_half[p][c];
      } else {
        // Q8_0 codes are signed; flipping the sign bit carries q + 128, which
        // the 1152 magic takes back out.
        const std::uint32_t words[8] = {
            a_codes[p][0].x, a_codes[p][0].y, a_codes[p][0].z, a_codes[p][0].w,
            a_codes[p][1].x, a_codes[p][1].y, a_codes[p][1].z, a_codes[p][1].w};
        const __half2 scale2 = __half2half2(
            __builtin_bit_cast(__half, static_cast<std::uint16_t>(a_d[p])));
        __half2 h[16];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          CodesToHalves(words[i] ^ 0x80808080U, magic, scale2, zero2, h[2 * i],
                        h[2 * i + 1]);
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint4 v;
          __builtin_memcpy(&v, &h[4 * c], 16);
          s_a[kk][row][swizzle(row, c)] = v;
        }
      }
    }
#pragma unroll
    for (int p = 0; p < kBPer; ++p) {
      const int idx = (p * kBlockThreads) + tid;
      if (idx >= kBUnits) {
        break;
      }
      const int t = idx / BK;
      const int kk = idx % BK;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        s_b[kk][t][swizzle(t, c)] = b_data[p][c];
      }
    }
  };

  v8f acc[kWaveRowTiles][kWaveTokTiles];
  // Separate K16 chains reduce FP32 accumulation error for the sensitive
  // unquantized router/gate projections, with the same order in every chunk.
  v8f acc_high[(kHalfWeights && !kHcUpChains) ? kWaveRowTiles : 1]
              [(kHalfWeights && !kHcUpChains) ? kWaveTokTiles : 1]{};
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      acc[i][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
    }
  }

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }
    // Keeps the next stage's loads ahead of the matrix work: scheduled
    // freely, the compiler sinks them below it and the commit waits on
    // the full memory latency.
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
#if (defined(LIE_QUALIFY_HC_LOCAL_CHAINS) && LIE_QUALIFY_HC_LOCAL_CHAINS == 1) || defined(LIE_QUALIFY_HC_NATIVE_CHAINS)
      // Keep each original K16 chain separate. Consume one operand half before
      // loading the other, rather than keeping both A/B halves live together.
      // This changes only independent-chain scheduling, not any dot-product
      // order or the rounded low+high publication below.
#pragma unroll
      for (int kc = 0; kc < 2; ++kc) {
        v16h a[kWaveRowTiles];
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          const int row = (((wave_row * kWaveRowTiles) + i) * 16) + sub_lane;
          uint4 c[2];
#pragma unroll
          for (int q = 0; q < 2; ++q)
            c[q] = s_a[kb][row][swizzle(row, q + kc * 2)];
          __builtin_memcpy(&a[i], &c[0], 32);
        }
#pragma unroll
        for (int j = 0; j < kWaveTokTiles; ++j) {
          const int t = (((wave_tok * kWaveTokTiles) + j) * 16) + sub_lane;
          uint4 c[2];
#pragma unroll
          for (int q = 0; q < 2; ++q)
            c[q] = s_b[kb][t][swizzle(t, q + kc * 2)];
          v16h b;
          __builtin_memcpy(&b, &c[0], 32);
#pragma unroll
          for (int i = 0; i < kWaveRowTiles; ++i) {
            if (kc == 0)
              acc[i][j] = Wmma(a[i], b, acc[i][j]);
            else
              acc_high[i][j] = Wmma(a[i], b, acc_high[i][j]);
          }
        }
      }
#else
      v16h a_lo[kWaveRowTiles];
      v16h a_hi[kWaveRowTiles];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int row = (((wave_row * kWaveRowTiles) + i) * 16) + sub_lane;
        uint4 c[4];
#pragma unroll
        for (int q = 0; q < (kHcUpChains ? 2 : 4); ++q) {
          c[q] = s_a[kb][row][swizzle(row, q + (kHcUpChains ? chain * 2 : 0))];
        }
        __builtin_memcpy(&a_lo[i], &c[0], 32);
        if constexpr (!kHcUpChains)
          __builtin_memcpy(&a_hi[i], &c[2], 32);
      }
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int t = (((wave_tok * kWaveTokTiles) + j) * 16) + sub_lane;
        uint4 c[4];
#pragma unroll
        for (int q = 0; q < (kHcUpChains ? 2 : 4); ++q) {
          c[q] = s_b[kb][t][swizzle(t, q + (kHcUpChains ? chain * 2 : 0))];
        }
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &c[0], 32);
        if constexpr (!kHcUpChains)
          __builtin_memcpy(&b_hi, &c[2], 32);
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          acc[i][j] = Wmma(a_lo[i], b_lo, acc[i][j]);
          if constexpr (kHalfWeights && !kHcUpChains)
            acc_high[i][j] = Wmma(a_hi[i], b_hi, acc_high[i][j]);
          else if constexpr (!kHcUpChains)
            acc[i][j] = Wmma(a_hi[i], b_hi, acc[i][j]);
        }
      }
#endif
    }
    __syncthreads();
  }

  if constexpr (kHalfWeights && !kHcUpChains) {
#pragma unroll
    for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j)
        acc[i][j] += acc_high[i][j];
    }
  }

  if constexpr (kHcMix) {
#if defined(LIE_QUALIFY_HC_REGISTER_EPILOGUE)
#include "hc_register_epilogue.inc"
#else
#if defined(LIE_QUALIFY_HC_NATIVE_CHAINS)
    static_assert(BM == 256 && BN == 128 && BK == 1 && WM * WN == 16);
#else
    static_assert((BM == 128 || BM == 256) && (BN == 64 || BN == 128) &&
                  BK == 1 && WM == 4 && WN == 2);
#endif
    constexpr unsigned kHiddenTile = BM / 4;
    constexpr unsigned kStreamStride = kHiddenTile + 1;
    constexpr unsigned kPlane = 16 * kStreamStride;
    static_assert(4 * kPlane * sizeof(float) <= sizeof(s_lds));
    float* gates = reinterpret_cast<float*>(s_lds);
    const std::size_t hidden = m / 4;
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int token_group = 0; token_group < WN; ++token_group) {
        if (wave_tok == token_group && (!kHcUpChains || chain == 0)) {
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
        __syncthreads();
        if constexpr (kHcUpChains) {
          // Each wave pair owns the original low/high K16 sums. Publish low,
          // then add high in F32 in the same order before any sigmoid/mix.
          if (chain == 1 && wave_tok == token_group) {
#pragma unroll
            for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
              for (int l = 0; l < 8; ++l) {
                const unsigned row =
                    (wave_row * kWaveRowTiles + i) * 16 + 2 * l + half_id;
                const unsigned pos =
                    (row % 4) * kPlane + sub_lane * kStreamStride + row / 4;
                gates[pos] = gates[pos] + acc[i][j][l];
              }
            }
          }
          __syncthreads();
        }
        // A half-wave writes all 64 hidden values of one token. The stream
        // planes are padded to avoid the gate transpose's LDS bank conflicts.
        const unsigned token_in_tile = tid / (kHiddenTile / 4);
        const unsigned h_local = (tid % (kHiddenTile / 4)) * 4;
        const std::size_t token =
            t_block + (token_group * kWaveTokTiles + j) * 16 + token_in_tile;
        const std::size_t h = r_block / 4 + h_local;
        // Smaller hidden tiles use only the lanes of 16 token rows.
        // All threads still reach both surrounding block barriers.
        if (token_in_tile < 16 && token < batch) {
          float4 value{0.0F, 0.0F, 0.0F, 0.0F};
#pragma unroll
          for (unsigned stream = 0; stream < 4; ++stream) {
            const float* g = gates + stream * kPlane +
                             token_in_tile * kStreamStride + h_local;
            const float4 v = LoadDeferredHcNorm(xn, norm_scales, norm_gamma,
                                                token, stream, hidden, h);
            // Preserve the separate mixer's F32 FMA rounding.
            value.x = __fmaf_rn(v.x, SigmoidF(g[0]), value.x);
            value.y = __fmaf_rn(v.y, SigmoidF(g[1]), value.y);
            value.z = __fmaf_rn(v.z, SigmoidF(g[2]), value.z);
            value.w = __fmaf_rn(v.w, SigmoidF(g[3]), value.w);
          }
          value.x *= 0.25F;
          value.y *= 0.25F;
          value.z *= 0.25F;
          value.w *= 0.25F;
#if defined(LIE_HC_DEFERRED_SSM_PANEL)
          // Both adjacent readers consume this one F16 panel. Keep the
          // deferred normalization and the four F32 FMAs above unchanged.
          __half* output = mixed_half + lie_ssm_packed_input_offset(token, h, hidden);
          *reinterpret_cast<__half2*>(output) = __floats2half2_rn(value.x, value.y);
          *reinterpret_cast<__half2*>(output + 2) = __floats2half2_rn(value.z, value.w);
#else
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
#endif
        }
        __syncthreads();
      }
    }
    return;
#endif
  }
