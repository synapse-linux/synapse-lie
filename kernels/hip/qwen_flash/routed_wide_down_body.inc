// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Shared wide down arithmetic. See routed_wide_down.hpp for provenance.
  constexpr int BK = 2;  // K32 blocks per stage
  constexpr int kTokTiles = BN / 16;
  constexpr bool kQ5 = kType == WeightType::kQ5_1;
  constexpr bool kMx = kType == WeightType::kMXFP4;
  static_assert(!kMxRowScale || kMx);
  // The C17 MXFP4 wide launch plan requires M2560/K640. Keep the
  // generic M/K bounds for the other weight formats and layouts.
  const std::size_t m = kMxRowScale ? 2560 : requested_m;
  const std::size_t k = kMxRowScale ? 640 : requested_k;
  using Output = std::conditional_t<kMx, float, __half>;
  static_assert(BN == 128 || (BN == 64 && kMx));
  constexpr int kBlockBytes = kMx ? 17 : kQ5 ? 24 : 34;
  // Activation stage: [kb][16-element quarter][token][16 B], as in
  // RoutedF16GEMMKernel, one padding slot per quarter plane.
  constexpr int kActStride = BN + 1;
  constexpr int kActBytes = BK * 4 * kActStride * 16;
  // Stage a group of tokens at a time, padded for aligned vector stores.
  constexpr int kOutStride = kFeatureTile + 8;
  constexpr int kStoreRows = 16 / sizeof(Output);
  constexpr int kStoreChunks = kFeatureTile / kStoreRows;
  constexpr int kEpiTokens = kMx ? kMxfp4EpilogueTokens : 64;
  static_assert(kWorkgroupThreads / 32 * 16 == kFeatureTile);
  static_assert((BN * BK * 4) % kWorkgroupThreads == 0);
  static_assert((kEpiTokens * kStoreChunks) % kWorkgroupThreads == 0);
  constexpr int kEpiBytes = kEpiTokens * kOutStride * sizeof(Output);
  constexpr int kLdsBytes = kActBytes > kEpiBytes ? kActBytes : kEpiBytes;
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_act = reinterpret_cast<uint4*>(lds);

  const std::int32_t tile = tiles[blockIdx.y];
  const int expert = tile & 0xFFFF;
  const int t_local = (tile >> 16) * BN;
  const int bucket_begin = pad_bounds[expert];
  const int bucket_rows = pad_bounds[expert + 1] - bucket_begin;
  const int live_tok_tiles =
      std::min(kTokTiles, (bucket_rows - t_local + 15) / 16);
  const int num_kb = static_cast<int>(k / 32);
  const int m_i = static_cast<int>(m);
  const std::size_t row_bytes = (k / 32) * kBlockBytes;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int r_block = static_cast<int>(blockIdx.x) * kFeatureTile;
  // The K16 half this lane decodes: lo where the WMMA reads A, hi in the
  // partner lane.
  const int f_c = half_id ^ (sub_lane & 1);
  const int row = r_block + (wave_id * 16) + sub_lane;
  const bool row_live = kMxRowScale || row < m_i;
  const std::uint8_t* w_row =
      static_cast<const std::uint8_t*>(w) +
      (static_cast<std::size_t>(expert) * m +
       static_cast<std::size_t>(row_live ? row : m_i - 1)) *
          row_bytes;

  // Activation fetch: BN tokens x (BK * 64) bytes per stage in 16-byte
  // chunks, eight per token.
  constexpr int kActFetch = BN * BK * 4 / kWorkgroupThreads;
  constexpr unsigned kActivationBytes = 20480u * LIE_QWEN_MXFP4_DOWN_K * sizeof(__half);
  const auto act_buffer = __builtin_amdgcn_make_buffer_rsrc(const_cast<__half*>(x),
      0, kActivationBytes, LIE_SSM_Q8_GFX1151_RESOURCE_FLAGS);
  const auto weight_buffer = __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(w),
      0, LIE_QWEN_MXFP4_DOWN_BYTES, LIE_SSM_Q8_GFX1151_RESOURCE_FLAGS);
  const __half* a_src[kActFetch];
  std::uint32_t a_offsets[kActFetch];
  int a_slot[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i) {
    const int chunk = tid + (i * kWorkgroupThreads);
    const int t = chunk / (BK * 4);
    const int sub = chunk % (BK * 4);
    const int c_row = t_local + t;
    const std::int32_t src =
        c_row < bucket_rows ? rows_in[bucket_begin + c_row] : -1;
    if constexpr (kTypedPlane) {
      a_offsets[i] = (static_cast<unsigned>(src >= 0 ? src : 0) * 640u + sub * 8u) * sizeof(__half);
    } else if constexpr (kMxPaddingRow) {
      // Padded columns are independent and the output map discards them.
      a_src[i] = x + (static_cast<std::size_t>(src >= 0 ? src : 0) * k) + (sub * 8);
    } else {
      a_src[i] = src >= 0 ? x + (static_cast<std::size_t>(src) * k) + (sub * 8)
                          : nullptr;
    }
    a_slot[i] = (sub * kActStride) + t;
  }

  // Each K64 plane stores aligned code vectors and a single pair
  // of scale bytes for each output row. Total bytes equal the original.
  constexpr std::size_t kStages = 640 / 64;
  constexpr int plane_rows = LIE_QWEN_MXFP4_PLANE_ROWS;
  const auto* plane_base = static_cast<const std::uint8_t*>(w) +
      (static_cast<std::size_t>(expert) * LIE_QWEN_MXFP4_DOWN_M +
       (row / plane_rows) * plane_rows) * (kStages * 34);
  const unsigned row_in_plane = row % plane_rows;

  // Raw weights (scale word and 16 code bytes per K32 block) in two sets:
  // a stage computes from one while the next stage loads into the other.
  // Activations pass through registers into LDS before each stage.
  uint4 w_codes[2][BK];
  std::uint32_t w_head[2][BK];  ///< Q8_0: d; Q5_1: d | m
  std::uint32_t w_high[2][BK];  ///< Q5_1: the block's high-bit word
  // Padding tokens keep whatever their slots held: their columns are never
  // stored, and WMMA columns do not mix.
  uint4 a_data[kActFetch];
#pragma unroll
  for (int i = 0; i < kActFetch; ++i)
    a_data[i] = make_uint4(0u, 0u, 0u, 0u);
  const auto fetch_stage = [&]<int S>(int kb0) {
    if constexpr (kTypedPlane) {
      static_assert(kPlane128);
      const unsigned plane_row = static_cast<unsigned>(expert) * LIE_QWEN_MXFP4_DOWN_M
          + (static_cast<unsigned>(row) & ~(plane_rows - 1u));
      const unsigned panel = plane_row * 340u + static_cast<unsigned>(kb0 / BK) * (plane_rows * 34u);
      const unsigned code_offset = panel + row_in_plane * 16u;
      const unsigned scale_offset = panel + (plane_rows * 32u) + row_in_plane * 2u;
      const auto pair = static_cast<std::uint16_t>(
          __builtin_amdgcn_raw_buffer_load_b16(weight_buffer, scale_offset, 0, 0));
      w_codes[S][0] = __builtin_bit_cast(uint4,
          __builtin_amdgcn_raw_buffer_load_b128(weight_buffer, code_offset, 0, 0));
      w_codes[S][1] = __builtin_bit_cast(uint4,
          __builtin_amdgcn_raw_buffer_load_b128(weight_buffer, code_offset + plane_rows * 16u, 0, 0));
      w_head[S][0] = pair & 0xffu;
      w_head[S][1] = pair >> 8;
    } else if constexpr (kPlane128) {
      static_assert(kMx && kMxRowScale);
      const auto* panel = plane_base + (kb0 / BK) * (plane_rows * 34);
      const auto* code = reinterpret_cast<const uint4*>(panel) + row_in_plane;
      const auto pair = reinterpret_cast<const std::uint16_t*>(panel + plane_rows * 32)[row_in_plane];
      w_codes[S][0] = code[0];
      w_codes[S][1] = code[plane_rows];
      w_head[S][0] = pair & 0xffu;
      w_head[S][1] = pair >> 8;
    } else {
#pragma unroll
      for (int b = 0; b < BK; ++b) {
        const std::uint8_t* blk = w_row + ((kb0 + b) * kBlockBytes);
        if constexpr (kQ5) {
          const uint2 head = *reinterpret_cast<const uint2*>(blk);
          w_head[S][b] = head.x;
          w_high[S][b] = head.y;
          // The 24-byte stride leaves every other code panel only 8-byte aligned.
          __builtin_memcpy(&w_codes[S][b], blk + 8, 16);
        } else if constexpr (kMx) {
          w_head[S][b] = *blk;
          __builtin_memcpy(&w_codes[S][b], blk + 1, 16);
        } else {
          w_head[S][b] = *reinterpret_cast<const std::uint16_t*>(blk);
          __builtin_memcpy(&w_codes[S][b], blk + 2 + (16 * f_c), 16);
        }
      }
    }
#pragma unroll
    for (int i = 0; i < kActFetch; ++i) {
      if constexpr (kTypedPlane) {
        const unsigned offset = a_offsets[i] + static_cast<unsigned>(kb0) * 64u;
        a_data[i] = __builtin_bit_cast(uint4,
            __builtin_amdgcn_raw_buffer_load_b128(act_buffer, offset, 0, 0));
      } else if (kMxPaddingRow || a_src[i] != nullptr) {
        a_data[i] = *reinterpret_cast<const uint4*>(a_src[i] + (kb0 * 32));
      }
    }
  };

  // Keep the first K16's zero input separate from the mutable partial so
  // the compiler can reuse it across K32 blocks and live token subtiles.
  v8f zero{};
  if constexpr (kMxPersistentZero) {
    static_assert(kMxRowScale);
    asm volatile("" : "+v"(zero));
  }

  v8f acc[kTokTiles];
#pragma unroll
  for (int j = 0; j < kTokTiles; ++j)
    acc[j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

  constexpr float kMagic = kQ5 ? -1024.0F : -1152.0F;
  const __half2 magic = __floats2half2_rn(kMagic, kMagic);
  const auto compute_stage = [&]<int S>() {
#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      v16h a_lo, a_hi;
      if constexpr (kMxRowScale) {
        // Decode both halves of a weight block in each lane. Bits match
        // the original magic-number conversion of signed 2*E2M1.
        const auto decode4 = [](uint32_t nibbles) {
          const uint32_t selectors = nibbles & 0x0f0f0f0fu;
          const uint32_t magnitude = nibbles & 0x07070707u;
          uint32_t sign = 0;
          if constexpr (!kMxPersistentZero) {
            const uint32_t nonzero = (magnitude + 0x7f7f7f7fu) & 0x80808080u;
            sign = ((nibbles & 0x08080808u) << 4) & nonzero;
          }
          // Adding 0x77 sets bit 7 for codes 9-15. The largest sum is
          // 0x86, so each byte advances independently.
          const uint32_t high = __builtin_amdgcn_perm(
              0x4a484644u, 0x42403c00u, magnitude) |
              (kMxPersistentZero ? ((selectors + 0x77777777u) & 0x80808080u) : sign);
          return make_uint2(__builtin_amdgcn_perm(high, 0, 0x05000400u),
                            __builtin_amdgcn_perm(high, 0, 0x07000600u));
        };
        const uint4 c = w_codes[S][kb];
        const uint32_t words[4] = {c.x,c.y,c.z,c.w};
        using v8u = __attribute__((__vector_size__(32))) uint32_t;
        v8u lo, hi;
#pragma unroll
        for(int i=0;i<4;++i) {
          const auto l = decode4(words[i]);
          const auto r = decode4(words[i] >> 4);
          lo[2*i]=l.x;
          lo[2*i+1]=l.y;
          hi[2*i]=r.x;
          hi[2*i+1]=r.y;
        }
        a_lo = __builtin_bit_cast(v16h, lo);
        a_hi = __builtin_bit_cast(v16h, hi);
      } else {
        // This lane's K16 half of the row's block, as RoutedF16GEMMKernel
        // forms it: (scale, bias) = (d, 0) for Q8_0, (d, m) for Q5_1.
        const std::uint32_t scale_bias = kMx ? 0x3c00u :
            kQ5 ? w_head[S][kb] : (row_live ? w_head[S][kb] : 0U);
        const __half2 sb = __builtin_bit_cast(__half2, scale_bias);
        const __half2 scale2 = __low2half2(sb);
        const __half2 bias2 = __high2half2(sb);
        const uint4 c = w_codes[S][kb];
        const std::uint32_t words[4] = {c.x, c.y, c.z, c.w};
        __half2 h[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          std::uint32_t nib;
          if constexpr (kQ5) {
            nib = ((words[i] >> (4U * f_c)) & 0x0F0F0F0FU) |
                  SpreadHighBits((w_high[S][kb] >> (16 * f_c + 4 * i)) & 0xFU);
          } else if constexpr (kMx) {
            const int2 pair = hip_quantized::get_int_from_table_16(
                static_cast<int>(words[i]), hip_formats::kvalues_mxfp4);
            nib = static_cast<std::uint32_t>(f_c ? pair.y : pair.x) ^ 0x80808080U;
          } else {
            nib = words[i] ^ 0x80808080U;
          }
          CodesToHalves(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
        }
        using v8u = __attribute__((__vector_size__(32))) std::uint32_t;
        v8u own;
        __builtin_memcpy(&own, &h[0], 32);
        v8u peer;
#pragma unroll
        for (int i = 0; i < 8; ++i)
          peer[i] = SwapHalves(own[i]);
        a_lo = __builtin_bit_cast(v16h, own);
        a_hi = __builtin_bit_cast(v16h, peer);
      }
      float local;
      v8f scales;
      if constexpr (kMx) {
        local = hip_support::ggml_hip_e8m0_to_fp32(w_head[S][kb]) * 0.5f;
        if constexpr (!kMxRowScale) {
#pragma unroll
          for (int i = 0; i < 8; ++i)
            scales[i] = __shfl(local, 2 * i + half_id, 32);
        }
      }
#pragma unroll
      for (int j = 0; j < kTokTiles; ++j) {
        // One token tile's LDS fragments live at a time (a compiler
        // barrier only): hoisting all eight spills registers.
        asm volatile("" ::: "memory");
        if (j >= live_tok_tiles)
          continue;
        const uint4* frag =
            s_act + ((kb * 4) * kActStride) + (j * 16) + sub_lane;
        uint4 b[4];
#pragma unroll
        for (int q = 0; q < 4; ++q)
          b[q] = frag[q * kActStride];
        v16h b_lo;
        v16h b_hi;
        __builtin_memcpy(&b_lo, &b[0], 32);
        __builtin_memcpy(&b_hi, &b[2], 32);
        if constexpr (kMx) {
          v8f partial{};
          if constexpr (kMxRowScale) {
            partial = Wmma(b_lo, a_lo, kMxPersistentZero ? zero : partial);
            partial = Wmma(b_hi, a_hi, partial);
          } else {
            partial = Wmma(a_lo, b_lo, partial);
            partial = Wmma(a_hi, b_hi, partial);
          }
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            const float scale = kMxRowScale ? local : scales[i];
            acc[j][i] = fmaf(scale, partial[i], acc[j][i]);
          }
        } else {
          acc[j] = Wmma(a_lo, b_lo, acc[j]);
          acc[j] = Wmma(a_hi, b_hi, acc[j]);
        }
      }
    }
  };

  const auto run_stage = [&]<int S>(int kb0) {
#pragma unroll
    for (int i = 0; i < kActFetch; ++i)
      s_act[a_slot[i]] = a_data[i];
    if constexpr (kLdsOnlyStageBarrier)
      RoutedLdsStageBarrier();
    else
      __syncthreads();
    if (kb0 + BK < num_kb)
      fetch_stage.template operator()<1 - S>(kb0 + BK);
    compute_stage.template operator()<S>();
    if constexpr (kLdsOnlyStageBarrier)
      RoutedLdsStageBarrier();
    else
      __syncthreads();
  };
  fetch_stage.template operator()<0>(0);
#pragma clang loop unroll(disable)
  for (int kb0 = 0; kb0 < num_kb; kb0 += 2 * BK) {
    run_stage.template operator()<0>(kb0);
    if (kMxRowScale || kb0 + BK < num_kb)
      run_stage.template operator()<1>(kb0 + BK);
  }

  // Lane (token n, rows 2i + half) holds acc[j][i]. Stage the values
  // and store each token's feature stripe as 16-byte chunks.
  if constexpr (kMxPersistentZero)
    asm volatile("" :: "v"(zero));
  Output* scratch = reinterpret_cast<Output*>(lds);
#pragma unroll
  for (int part = 0; part < BN / kEpiTokens; ++part) {
    if (part * (kEpiTokens / 16) >= live_tok_tiles)
      break;
    if (part > 0)
      __syncthreads();
#pragma unroll
    for (int jj = 0; jj < kEpiTokens / 16; ++jj) {
      const int j = part * (kEpiTokens / 16) + jj;
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int token = (jj * 16) + (kMxRowScale ? 2*i + half_id : sub_lane);
        const int row = wave_id * 16 + (kMxRowScale ? sub_lane : 2*i + half_id);
        const int slot = token * kOutStride + row;
        if constexpr (kMx)
          scratch[slot] = acc[j][i];
        else
          scratch[slot] = __float2half(acc[j][i]);
      }
    }
    __syncthreads();
#pragma unroll
    for (int unit = 0; unit < kEpiTokens * kStoreChunks / kWorkgroupThreads; ++unit) {
      const int flat = (unit * kWorkgroupThreads) + tid;
      const int tr = flat / kStoreChunks;
      const int chunk = flat % kStoreChunks;
      const int t = t_local + (part * kEpiTokens) + tr;
      const int r = r_block + (chunk * kStoreRows);
      if (t >= bucket_rows || (!kMxRowScale && r >= m_i))
        continue;
      const std::int32_t dst = rows_out[bucket_begin + t];
      if (dst < 0)
        continue;
      const Output* src = scratch + (tr * kOutStride) + chunk * kStoreRows;
      Output* o = out + (static_cast<std::size_t>(dst) * m) + r;
      if (m % kStoreRows == 0) {
        *reinterpret_cast<uint4*>(o) = *reinterpret_cast<const uint4*>(src);
      } else {
        for (int e = 0; e < kStoreRows && r + e < m_i; ++e)
          o[e] = src[e];
      }
    }
  }
