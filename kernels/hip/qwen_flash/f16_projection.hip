// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// One preserved numerical template for ordinary and fused projections.
#include "lie/hip_qwen_f16_projection.h"
#include "lie/hip_qwen_ssm_operand.h"
#include "f16_math.hpp"
#include "q8_layout.hpp"
#include "hc_mix_epilogue.hpp"
#include "rope.hpp"
#include "scalar.hpp"
#include <type_traits>
namespace lie::qwen_hip::f16_projection {
using namespace f16_math;
using namespace q8_layout;
using scalar::kThreads;
using scalar::SigmoidF;
using scalar::SiluF;
using scalar::WaveSum;
using hc_mix::HcMixEpilogueVec4Kernel;
using hc_mix::HcMixEpilogueF16Kernel;
namespace {
// Keep the separate four-tap convolution's F32 rounding order when its
// inputs come from the projection's LDS tile.
__device__ __forceinline__ float SsmConv4Value(float4 w, float x0, float x1,
                                               float x2, float x3) {
  float acc = __fmaf_rn(w.x, x0, __fmul_rn(w.y, x1));
  acc = __fmaf_rn(w.z, x2, acc);
  acc = __fmaf_rn(w.w, x3, acc);
  return SiluF(acc);
}

constexpr unsigned kSsmProjectionTileTokens = 32;

// The fused projection leaves each 32-token tile's first and last three
// raw rows in qkv. Only the first three convolutions need another tile or
// the previous chunk's history; all other rows are produced in LDS.
__global__ void SsmConvBoundaryKernel(const float* qkv, const float* w,
                                      const float* history, float* out,
                                      std::uint32_t n_tokens,
                                      std::uint32_t channels,
                                      std::uint32_t stride) {
  const std::uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const std::uint32_t t = blockIdx.y * kSsmProjectionTileTokens + blockIdx.z;
  if (c >= channels || t >= n_tokens) {
    return;
  }
  const float4 taps = *reinterpret_cast<const float4*>(w + c * 4);
  float v[4];
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int src = static_cast<int>(t) - 3 + j;
    v[j] = src < 0 ? history[static_cast<std::size_t>(src + 3) * channels + c]
                   : qkv[static_cast<std::size_t>(src) * stride + c];
  }
  out[static_cast<std::size_t>(t) * channels + c] =
      SsmConv4Value(taps, v[0], v[1], v[2], v[3]);
}

// Optional output layout for the stacked QKV projection. The projection's
// 256-row tile covers one query, gate, key or value head.
struct AttentionProjectionOutput {
  const float* q_gamma;
  const float* k_gamma;
  float* query;
  float* gate;
  __half* keys;
  __half* values;
  const std::uint32_t* position;
  float theta;
  float eps;
  const lie_qwen_device_rope* rope;
};

/// Dense F16 WMMA GEMM over Q8_0 or F16 weights: block = BM rows x BN tokens,
/// BK 32-element K blocks per LDS stage, waves = WM row groups x WN token
/// groups. The codes are dequantized to F16 once per stage as they are
/// committed to LDS (magic-number F16 construction, exact for a Q8_0 code),
/// and the activations are F16 rows [batch][k], so the matrix cores
/// accumulate in F32 with no per-block scaling. F16 weights skip decoding
/// and use the same ordered K16 products. y is [batch][m].
template<int BM, int BN, int BK, int WM, int WN, int kRowGroup = 1,
         bool kHcMix = false, bool kSsmConv = false, bool kAttention = false,
         bool kHalfWeights = false, bool kHcUpChains = false,
         bool kSsmScratchReuse = false, bool kPreparedSsmWeights = false,
         bool kSsmSlidingEpilogue = false>
__launch_bounds__(kHcUpChains ? 512 : 256) __global__ void DenseF16GEMMKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::size_t batch, std::size_t runtime_m,
    std::size_t runtime_k,
    const std::conditional_t<kHalfWeights, float, __half>* xn = nullptr,
    __half* mixed_half = nullptr, void* mixed_q8 = nullptr,
    const float* conv_w = nullptr, float* conv_out = nullptr,
    AttentionProjectionOutput attention = {}) {
  // DenseF16SsmGemm already requires this M/K shape before launch.
  // Keep batch dynamic, including ragged token tiles and history tails.
  const std::size_t m = kSsmConv ? 16384 : runtime_m;
  const std::size_t k = kSsmConv ? 2560 : runtime_k;
  // Prepared Q8 operands affect only weight loading. kHalfWeights also
  // selects a different HC/input accumulation contract and must stay false.
  static_assert(!kPreparedSsmWeights || (kSsmConv && !kHalfWeights &&
    !kHcMix && !kAttention && !kHcUpChains && !kSsmScratchReuse &&
    BM==256 && BN==128 && BK==2 && WM==8 && WN==1 && kRowGroup==1));
  constexpr bool kStoredHalf = kHalfWeights || kPreparedSsmWeights;
  static_assert(!kSsmSlidingEpilogue || (kSsmConv && !kStoredHalf &&
    !kHcMix && !kAttention && !kHcUpChains && !kSsmScratchReuse &&
    BM==256 && BN==128 && BK==2 && WM==8 && WN==1 && kRowGroup==1));
  static_assert(WM * WN == 8, "256 threads is 8 waves");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;
  // Weight and activation K blocks staged per thread; a unit past the
  // stage's block count is idle.
  static_assert(!kHcUpChains ||
                (kHalfWeights && kHcMix && BM == 256 && BN == 128));
  constexpr int kBlockThreads = kHcUpChains ? 512 : 256;
  constexpr int kAUnits = BM * BK;
  constexpr int kBUnits = BN * BK;
  constexpr int kAPer = (kAUnits + kBlockThreads - 1) / kBlockThreads;
  constexpr int kBPer = (kBUnits + kBlockThreads - 1) / kBlockThreads;

  // One K block of one row or token is four 16-byte chunks; the chunks of
  // nearby rows are permuted so a fragment read (one row per lane, 64-byte
  // stride) covers all bank groups.
  static_assert(!kSsmScratchReuse || (kSsmConv && !kHcMix && !kAttention &&
                !kHalfWeights && !kHcUpChains && BM == 256 && BN == 64 &&
                BK == 1 && WM == 8 && WN == 1 && kRowGroup == 1));
  constexpr int kSsmScratchSlices = kSsmScratchReuse ? 4 : 8;
  constexpr int kLdsChunks = BK * (BM + BN) * 4;
  constexpr int kTransposeChunks = 8 * 16 * 36 * sizeof(float) / sizeof(uint4);
  constexpr int kComputeStorage =
      kLdsChunks < kTransposeChunks ? kTransposeChunks : kLdsChunks;
  // The smaller SSM feature tile retains the original per-wave 32-token
  // convolution transpose; its compute panels alone are not large enough.
  constexpr int kSsmTransposeChunks =
      kSsmConv ? kSsmScratchSlices * kSsmProjectionTileTokens * 36 * sizeof(float) / sizeof(uint4) : 0;
  constexpr int kLdsStorage = kComputeStorage < kSsmTransposeChunks
                                ? kSsmTransposeChunks : kComputeStorage;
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
    // Both SSM geometries cover full feature tiles and full K32 blocks.
    a_live[p] = kSsmConv || (idx < kAUnits && r < m_i);
    // Interleave the four gate streams within the tile, without repacking
    // weights. Each group of four rows produces one mixed hidden element.
    const int weight_row = kHcMix ? (r % 4) * (m_i / 4) + r / 4 : r;
    a_ptr[p] = w_bytes +
               static_cast<std::size_t>(a_live[p] ? weight_row : (m_i - 1)) *
                   static_cast<std::size_t>(num_kb) * (kStoredHalf ? 64 : 34);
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
  uint4 a_half[kStoredHalf ? kAPer : 1][4];
  std::uint32_t a_d[kAPer];
  uint4 b_data[kBPer][4];

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kAPer; ++p) {
      const int kb = kb0 + (((p * kBlockThreads) + tid) % BK);
      const bool live = kSsmConv || (a_live[p] && kb < num_kb);
      if constexpr (kStoredHalf) {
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
      if (b_ptr[p] != nullptr && (kSsmConv || kb < num_kb)) {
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
      if constexpr (kStoredHalf) {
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

  if constexpr (kAttention) {
    static_assert(BM == 256 && BN == 128 && BK == 2 && WM == 8 && WN == 1);
    static_assert(!kHcMix && !kSsmConv && kRowGroup == 1);
    constexpr unsigned stride = 36, dim = 256, width = 6144, kvwidth = 512;
    float* scratch = reinterpret_cast<float*>(s_lds);
    float* tile = scratch + wave_id * 16 * stride;
    const unsigned projection_head = r_block / 256;
    const bool query = projection_head < 48 && (projection_head % 2) == 0;
    const bool key = projection_head >= 48 && projection_head < 50;
    const bool gate = projection_head < 48 && (projection_head % 2) == 1;
    const unsigned head =
        projection_head < 48 ? projection_head / 2 : projection_head % 2;
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile[sub_lane * stride + 2 * l + half_id] = acc[0][j][l];
        tile[sub_lane * stride + 16 + 2 * l + half_id] = acc[1][j][l];
      }
      __syncthreads();
#pragma unroll
      for (unsigned phase = 0; phase < 2; ++phase) {
        // One wave handles a token, emulating its original eight-wave norm.
        const unsigned tok_local = wave_id * 2 + phase;
        const std::size_t tok = t_block + j * 16 + tok_local;
        if (tok < batch) {
          float v[8];
#pragma unroll
          for (unsigned c = 0; c < 8; ++c)
            v[c] = scratch[(c * 16 + tok_local) * stride + lane_id];
          if (query || key) {
            float total = 0.0F;
#pragma unroll
            for (unsigned c = 0; c < 8; ++c) {
              // Match the separate norm: round each square and each wave sum
              // before accumulating the eight partials in their original order.
              float sq = v[c] * v[c];
              asm volatile("" : "+v"(sq));
              float ss = WaveSum(sq);
              asm volatile("" : "+v"(ss));
              total += ss;
              asm volatile("" : "+v"(total));
            }
            const float scale = rsqrtf(total / 256.0F + attention.eps);
            const float* gamma = query ? attention.q_gamma : attention.k_gamma;
#pragma unroll
            for (unsigned c = 0; c < 8; ++c) {
              v[c] = v[c] * scale;
              asm volatile("" : "+v"(v[c]));
              v[c] = v[c] * gamma[c * 32 + lane_id];
              asm volatile("" : "+v"(v[c]));
            }
            const float freq = rope::LieRopeFrequency(attention.rope, attention.theta, lane_id, 64);
            float sn = 0.0F, cs = 0.0F;
            sincosf(rope::RopePosition(
                        attention.rope, *attention.position + tok, lane_id) *
                        freq,
                    &sn, &cs);
            rope::LieRopeScale(attention.rope, &sn, &cs);
            const float lo = __fmaf_rn(v[0], cs, -__fmul_rn(v[1], sn));
            const float hi = __fmaf_rn(v[0], sn, __fmul_rn(v[1], cs));
            v[0] = lo;
            v[1] = hi;
          }
#pragma unroll
          for (unsigned c = 0; c < 8; ++c) {
            const unsigned col = c * 32 + lane_id;
            if (query)
              attention.query[tok * width + head * dim + col] = v[c];
            else if (gate)
              attention.gate[tok * width + head * dim + col] = v[c];
            else if (key)
              attention.keys[std::size_t(*attention.position + tok) * kvwidth +
                             head * dim + col] = __float2half_rn(v[c]);
            else
              attention
                  .values[std::size_t(*attention.position + tok) * kvwidth +
                          head * dim + col] = __float2half_rn(v[c]);
          }
        }
      }
      __syncthreads();
    }
    return;
  }

  if constexpr (kHcMix) {
    static_assert((BM == 128 || BM == 256) && (BN == 64 || BN == 128) &&
                  BK == 1 && WM == 4 && WN == 2);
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
            const float4 v = Load4(xn + token * m + stream * hidden + h);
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
        __syncthreads();
      }
    }
    return;
  }

  // Transpose the result through LDS, two row tiles at a time, so every
  // global store covers 32 consecutive rows of one token: a full 128-byte
  // line (half lines cost a read-modify-write on the fabric).
  // Four padding floats reduce scatter bank conflicts and retain float4
  // alignment for both output stores and the fused convolution's reads.
  constexpr unsigned kOutputStride = 36;
  // Pair token tiles for SSM: half as many convolutions cross a tile edge.
  // The larger transpose still fits the projection's existing LDS allocation.
  constexpr unsigned kOutputTokens = kSsmConv ? kSsmProjectionTileTokens : 16;
  constexpr unsigned kOutputGroups = kOutputTokens / 16;
  static_assert(kSsmScratchSlices * kOutputTokens * kOutputStride * sizeof(float) <=
                sizeof(s_lds));
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  float* tile_scratch =
      reinterpret_cast<float*>(s_lds) +
      (kSsmScratchReuse ? wave_id % 4 : wave_id) * kOutputTokens * kOutputStride;
  // The GEMM's final block barrier above retires all A/B readers. Four
  // private slices can now be reused by two complete-wave cohorts. Every
  // thread reaches the cohort barrier, including inactive cohort waves.
#pragma unroll
  for (unsigned cohort = 0; cohort < (kSsmScratchReuse ? 2u : 1u); ++cohort) {
    if (!kSsmScratchReuse || static_cast<unsigned>(wave_id / 4) == cohort) {
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; i += 2) {
        // Diagnostic feature ownership: one lane retains one channel's four
        // taps across all token tiles. The original matrix loop and transpose
        // above are unchanged; no persistent layout or precision changes.
        const unsigned sliding_row = r_block +
            ((wave_row * kWaveRowTiles + i) * 16) + lane_id;
        float4 sliding_taps{};
        if constexpr (kSsmSlidingEpilogue) {
          if (sliding_row < 10240)
            sliding_taps = *reinterpret_cast<const float4*>(
                conv_w + static_cast<std::size_t>(sliding_row) * 4);
        }
#pragma unroll
        for (int j = 0; j < kWaveTokTiles; j += kOutputGroups) {
#pragma unroll
          for (unsigned group = 0; group < kOutputGroups; ++group) {
            // scratch[token][row], with 32 output rows per token.
#pragma unroll
            for (int l = 0; l < 8; ++l) {
              tile_scratch[((sub_lane + group * 16) * kOutputStride) + (2 * l) +
                           half_id] = acc[i][j + group][l];
              tile_scratch[((sub_lane + group * 16) * kOutputStride) + 16 +
                           (2 * l) + half_id] = acc[i + 1][j + group][l];
            }
          }
          __builtin_amdgcn_wave_barrier();
          const std::size_t r0 =
              static_cast<std::size_t>(r_block) +
              static_cast<std::size_t>((((wave_row * kWaveRowTiles) + i) * 16));
          const std::size_t t0 =
              static_cast<std::size_t>(t_block) +
              static_cast<std::size_t>((((wave_tok * kWaveTokTiles) + j) * 16));
          if constexpr (kSsmSlidingEpilogue) {
            // Neighbor lanes cover consecutive channels. A 32-token tile is
            // read once per feature, carrying the previous three exact F32
            // values instead of reloading overlapping four-tap windows.
            // The first three outputs still belong to SsmConvBoundaryKernel.
            float x0 = 0.0F, x1 = 0.0F, x2 = 0.0F;
#pragma unroll
            for (unsigned tok_l = 0; tok_l < kOutputTokens; ++tok_l) {
              const std::size_t tok = t0 + tok_l;
              if (tok < batch) {
                const float current = tile_scratch[tok_l * kOutputStride + lane_id];
                if (sliding_row >= 10240 || tok_l < 3 ||
                    tok_l >= kOutputTokens - 3 || tok + 3 >= batch)
                  y[tok * m + sliding_row] = current;
                if (sliding_row < 10240 && tok_l >= 3)
                  conv_out[tok * 10240 + sliding_row] =
                      SsmConv4Value(sliding_taps, x0, x1, x2, current);
                x0 = x1;
                x1 = x2;
                x2 = current;
              }
            }
          } else {
#pragma unroll
          for (unsigned group = 0; group < kOutputGroups; ++group) {
            // Lane pair (2p, 2p + 1) stores token p's 32 rows as eight float4.
            const int tok_l = (lane_id >> 1) + group * 16;
            const int row_l = (lane_id & 1) * 16;
            const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
            const auto* src = reinterpret_cast<const float4*>(
                tile_scratch + (tok_l * kOutputStride) + row_l);
            if constexpr (kSsmConv) {
              static_assert((BN == 128 && BK == 2 &&
                             ((BM == 256 && WM == 8 && WN == 1) ||
                              (BM == 128 && WM == 4 && WN == 2))) ||
                            (BM == 256 && BN == 64 && BK == 1 && WM == 8 && WN == 1) ||
                            (BM == 128 && BN == 256 && BK == 2 && WM == 4 && WN == 2));
              static_assert(!kHcMix && kRowGroup == 1);
              constexpr std::uint32_t channels = 10240;
              if (tok < batch) {
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                  const unsigned row = r0 + row_l + v * 4;
                  // Every float4 row fits the SSM M16384 grid.
                  const float4 current = src[v];
                  if (row >= channels || tok_l < 3 || tok_l >= kOutputTokens - 3 ||
                      tok + 3 >= batch) {
                    *reinterpret_cast<float4*>(y + tok * m + row) = current;
                  }
                  if (row < channels && tok_l >= 3) {
                    const float4 x0 = *reinterpret_cast<const float4*>(
                        tile_scratch + (tok_l - 3) * kOutputStride + row_l + v * 4);
                    const float4 x1 = *reinterpret_cast<const float4*>(
                        tile_scratch + (tok_l - 2) * kOutputStride + row_l + v * 4);
                    const float4 x2 = *reinterpret_cast<const float4*>(
                        tile_scratch + (tok_l - 1) * kOutputStride + row_l + v * 4);
                    const float4 w0 =
                        *reinterpret_cast<const float4*>(conv_w + (row + 0) * 4);
                    const float4 w1 =
                        *reinterpret_cast<const float4*>(conv_w + (row + 1) * 4);
                    const float4 w2 =
                        *reinterpret_cast<const float4*>(conv_w + (row + 2) * 4);
                    const float4 w3 =
                        *reinterpret_cast<const float4*>(conv_w + (row + 3) * 4);
                    const float4 value{
                        SsmConv4Value(w0, x0.x, x1.x, x2.x, current.x),
                        SsmConv4Value(w1, x0.y, x1.y, x2.y, current.y),
                        SsmConv4Value(w2, x0.z, x1.z, x2.z, current.z),
                        SsmConv4Value(w3, x0.w, x1.w, x2.w, current.w)};
                    *reinterpret_cast<float4*>(conv_out + tok * channels + row) =
                        value;
                  }
                }
              }
            } else {
              if (tok < batch && r0 + 32 <= m && ((tok * m) % 4 == 0)) {
                auto* dst = reinterpret_cast<float4*>(
                    y + (tok * m) + r0 + static_cast<std::size_t>(row_l));
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                  dst[q] = src[q];
                }
              } else if (tok < batch) {
#pragma unroll
                for (int q = 0; q < 16; ++q) {
                  const std::size_t r = r0 + static_cast<std::size_t>(row_l + q);
                  if (r < m) {
                    y[(tok * m) + r] =
                        tile_scratch[(tok_l * kOutputStride) + row_l + q];
                  }
                }
              }
            }
          }
          }
          __builtin_amdgcn_wave_barrier();
        }
      }
    } // Active complete-wave cohort; no block barrier inside this predicate.
    if constexpr (kSsmScratchReuse) {
      if (cohort == 0) __syncthreads(); // All four slices retired before reuse.
    }
  }
}


bool AttentionF16GemmOwned(const void* weights, const __half* input,
                      const float* q_gamma, const float* k_gamma, float* query,
                      float* gate, __half* keys, __half* values,
                      std::uint32_t n_tokens, const std::uint32_t* position,
                      float theta, float eps, hipStream_t stream,
                      const lie_qwen_device_rope* rope, const lie_qwen_f16_projection_plan& plan) {
  const AttentionProjectionOutput output{q_gamma, k_gamma,  query, gate, keys,
                                         values,  position, theta, eps,  rope};
  hipLaunchKernelGGL(
      (DenseF16GEMMKernel<256, 128, 2, 8, 1, 1, false, false, true>),
      dim3(plan.grid_x, plan.grid_y), dim3(plan.threads), 0, stream, weights,
      input, nullptr, n_tokens, 13312, 2560, nullptr, nullptr, nullptr, nullptr,
      nullptr, output);
  return true;
}

bool HcMixF16GemmOwned(const void* up, const __half* low_rank, const __half* xn,
                  const float* inject_w, float* mixed, __half* mixed_half,
                  void* mixed_q8, float* inject, std::uint32_t n_tokens,
                  std::uint32_t hidden, std::uint32_t rank,
                  hipStream_t stream, const lie_qwen_f16_projection_plan& plan) {

  const dim3 grid(plan.grid_x, plan.grid_y);
  hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 1, 4, 2, 8, true>), grid,
                     dim3(plan.threads), 0, stream, up, low_rank, mixed, n_tokens,
                     4 * hidden, rank, xn, mixed_half, mixed_q8);
  if (inject_w != nullptr) {
    const dim3 inject_grid(plan.inject_parts, n_tokens);
    hipLaunchKernelGGL((HcMixEpilogueF16Kernel<false>), inject_grid,
                       dim3(plan.inject_threads), 0, stream, xn, nullptr, inject_w,
                       nullptr, nullptr, nullptr, inject, hidden);
  }
  return true;
}

bool HcMixRawF16GemmOwned(const void* up, const __half* low_rank, const float* xn,
                     const float* inject_w, float* mixed, __half* mixed_half,
                     float* inject, std::uint32_t n_tokens,
                     std::uint32_t hidden, std::uint32_t rank,
                     hipStream_t stream, const lie_qwen_f16_projection_plan& plan) {

  // Original half weights and the existing F32 normalized streams. Interleave
  // gate rows only in the fetch addresses; no persistent weight repacking.
  const dim3 grid(plan.grid_x, plan.grid_y);
  hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 1, 4, 2, 8, true, false,
                                         false, true, true>),
                     grid, dim3(plan.threads), 0, stream, up, low_rank, mixed, n_tokens,
                     4 * hidden, rank, xn, mixed_half, nullptr);
  if (inject_w != nullptr) {
    // Keep the original F32 inject products, partials and reduction order.
    // This specialization omits only the gate read and mixed-row output.
    hipLaunchKernelGGL((HcMixEpilogueVec4Kernel<float, false>),
                       dim3(n_tokens, plan.inject_parts),
                       dim3(plan.inject_threads), 0, stream, xn, nullptr, inject_w,
                       nullptr, inject, hidden);
  }
  return true;
}

bool HcMixRawQ8F16GemmOwned(const void* up, const __half* low_rank, const float* xn,
                       const float* inject_w, float* mixed, __half* mixed_half,
                       void* mixed_q8, float* inject, std::uint32_t n_tokens,
                       std::uint32_t hidden, std::uint32_t rank,
                       hipStream_t stream, const lie_qwen_f16_projection_plan& plan) {

  // Original half weights and the existing F32 normalized streams. Interleave
  // gate rows only in the fetch addresses; no persistent weight repacking.
  const dim3 grid(plan.grid_x, plan.grid_y);
  hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 1, 4, 2, 8, true, false,
                                         false, true, true>),
                     grid, dim3(plan.threads), 0, stream, up, low_rank, mixed, n_tokens,
                     4 * hidden, rank, xn, mixed_half, mixed_q8);
  if (hipGetLastError() != hipSuccess)
    return false;
  if (inject_w != nullptr) {
    // Keep the original F32 inject products, partials and reduction order.
    // This specialization omits only the gate read and mixed-row output.
    hipLaunchKernelGGL((HcMixEpilogueVec4Kernel<float, false>),
                       dim3(n_tokens, plan.inject_parts),
                       dim3(plan.inject_threads), 0, stream, xn, nullptr, inject_w,
                       nullptr, inject, hidden);
  }
  return hipGetLastError() == hipSuccess;
}

bool UnquantizedF16GemmOwned(const void* w, const __half* x, float* out,
                        std::size_t batch, std::size_t m, std::size_t k,
                        hipStream_t stream, const lie_qwen_f16_projection_plan& plan) {
  // Original F16 HC weights use the same raw-half WMMA pipeline as the
  // unquantized router. Retain the two FP32 K16 accumulation chains; only
  // macro-tile geometry differs. The caller has already narrowed inputs.
  if (plan.route == LIE_QWEN_F16_HALF_HC_DOWN) {
    // Group all five row tiles around one 128-token input stripe. The
    // original F16 full-batch input alone exceeds the 32 MiB cache.
    hipLaunchKernelGGL(
        (DenseF16GEMMKernel<64, 128, 2, 2, 4, 5, false, false, false, true>),
        dim3(plan.grid_x, plan.grid_y), dim3(plan.threads), 0, stream, w, x, out,
        batch, m, k);
    return true;
  }
  if (plan.route == LIE_QWEN_F16_HALF_HC_UP) {
    hipLaunchKernelGGL(
        (DenseF16GEMMKernel<128, 128, 1, 4, 2, 8, false, false, false, true>),
        dim3(plan.grid_x, plan.grid_y), dim3(plan.threads), 0, stream, w, x, out,
        batch, m, k);
    return true;
  }
  hipLaunchKernelGGL(
      (DenseF16GEMMKernel<64, 64, 2, 2, 4, 1, false, false, false, true>),
      dim3(plan.grid_x, plan.grid_y), dim3(plan.threads), 0, stream, w, x,
      out, batch, m, k);
  return true;
}

bool DenseF16GemmOwned(const void* w, const __half* x, float* out, std::size_t batch,
                  std::size_t m, std::size_t k, hipStream_t stream, const lie_qwen_f16_projection_plan& plan) {

  // The same tile plan as the W8A8 route: a 128-token macro tile for wide
  // batches, 64-row tiles for narrow projections, 64 tokens below 96.
  constexpr int kBM = 128;
  if (plan.route == LIE_QWEN_F16_OUTPUT_TILE128) {
    // Plain K6144 output: no SSM/convolution transpose or history. Preserve
    // each output's K16 sequence; trade output reuse for fewer live fragments.
    hipLaunchKernelGGL((DenseF16GEMMKernel<128, 128, 2, 4, 2>),
                      dim3(plan.grid_x, plan.grid_y),dim3(plan.threads),0,stream,
                      w,x,out,batch,m,k);
  } else if (plan.route == LIE_QWEN_F16_NARROW) {
    constexpr int kBN = 128;
    constexpr int kNarrowBM = 64;
    const dim3 grid(plan.grid_x, plan.grid_y);
    hipLaunchKernelGGL((DenseF16GEMMKernel<kNarrowBM, kBN, 2, 2, 4>), grid,
                       dim3(plan.threads), 0, stream, w, x, out, batch, m, k);
  } else if (plan.route != LIE_QWEN_F16_SHORT) {
    // 64 x 64 wave tiles: half the LDS fragment bytes per matrix product
    // of the 32 x 64 tile (the F16 fragments are twice the int8 ones).
    constexpr int kWideBM = 256;
    constexpr int kBN = 128;
    const dim3 grid(plan.grid_x, plan.grid_y);
    if (plan.route == LIE_QWEN_F16_HC_UP) {
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 1, 4, 2, 8>), grid,
                         dim3(plan.threads), 0, stream, w, x, out, batch, m, k);
    } else if (plan.route == LIE_QWEN_F16_EIGHT_ROWS) {
      // Eight row groups reuse each weight fragment across all token tiles
      // and keep fewer weight fragments live. K accumulation is unchanged.
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 2, 8, 1>), grid,
                         dim3(plan.threads), 0, stream, w, x, out, batch, m, k);
    } else {
      hipLaunchKernelGGL((DenseF16GEMMKernel<kWideBM, kBN, 1, 4, 2>), grid,
                         dim3(plan.threads), 0, stream, w, x, out, batch, m, k);
    }
  } else {
    constexpr int kBN = 64;
    const dim3 grid(plan.grid_x, plan.grid_y);
    hipLaunchKernelGGL((DenseF16GEMMKernel<kBM, kBN, 4, 4, 2>), grid,
                       dim3(plan.threads), 0, stream, w, x, out, batch, m, k);
  }
  return true;
}

template<bool kPreparedWeights = false>
bool DenseF16SsmGemmOwned(const void* w, const __half* x, const float* conv_w,
                     const float* history, float* qkvz, float* convolved,
                     std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
                     std::uint32_t channels, std::uint32_t kernel,
                     hipStream_t stream, const lie_qwen_f16_projection_plan& plan) {

  if constexpr(kPreparedWeights) {
    hipLaunchKernelGGL((DenseF16GEMMKernel<256,128,2,8,1,1,false,true,
                                        false,false,false,false,true>),
                     dim3(plan.grid_x,plan.grid_y),dim3(plan.threads),0,stream,
                     w,x,qkvz,n_tokens,m,k,nullptr,nullptr,nullptr,conv_w,convolved);
  } else if(plan.route == LIE_QWEN_F16_CONV_SLIDING) {
    hipLaunchKernelGGL((DenseF16GEMMKernel<256,128,2,8,1,1,false,true,
                                        false,false,false,false,false,true>),
                     dim3(plan.grid_x,plan.grid_y),dim3(plan.threads),0,stream,
                     w,x,qkvz,n_tokens,m,k,nullptr,nullptr,nullptr,conv_w,convolved);
  } else if(plan.route == LIE_QWEN_F16_CONV_TILE128) {
    hipLaunchKernelGGL((DenseF16GEMMKernel<128, 128, 2, 4, 2, 1, false, true>),
                     dim3(plan.grid_x, plan.grid_y), dim3(plan.threads), 0,
                     stream, w, x, qkvz, n_tokens, m, k, nullptr, nullptr,
                     nullptr, conv_w, convolved);
  } else if(plan.route == LIE_QWEN_F16_CONV_ASPECT) {
    // Same tile area, K stages and 2x8 accumulator fragments per wave as
    // the original. Trade duplicate Q8 decoding for F16 token delivery.
    hipLaunchKernelGGL((DenseF16GEMMKernel<128, 256, 2, 4, 2, 1, false, true>),
                     dim3(plan.grid_x, plan.grid_y), dim3(plan.threads), 0,
                     stream, w, x, qkvz, n_tokens, m, k, nullptr, nullptr,
                     nullptr, conv_w, convolved);
  } else if(plan.route == LIE_QWEN_F16_CONV_TILE64) {
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 64, 1, 8, 1, 1, false, true>),
                     dim3(plan.grid_x, plan.grid_y), dim3(plan.threads), 0,
                     stream, w, x, qkvz, n_tokens, m, k, nullptr, nullptr,
                     nullptr, conv_w, convolved);
  } else if(plan.route == LIE_QWEN_F16_CONV_TILE64_COMPACT) {
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 64, 1, 8, 1, 1, false, true,
                                        false, false, false, true>),
                     dim3(plan.grid_x, plan.grid_y), dim3(plan.threads), 0,
                     stream, w, x, qkvz, n_tokens, m, k, nullptr, nullptr,
                     nullptr, conv_w, convolved);
  } else {
    hipLaunchKernelGGL((DenseF16GEMMKernel<256, 128, 2, 8, 1, 1, false, true>),
                     dim3(plan.grid_x, plan.grid_y), dim3(plan.threads), 0,
                     stream, w, x, qkvz, n_tokens, m, k, nullptr, nullptr,
                     nullptr, conv_w, convolved);
  }
  hipLaunchKernelGGL(
      SsmConvBoundaryKernel,
      dim3(plan.boundary_grid_x, plan.boundary_grid_y, 3),
      dim3(plan.threads), 0, stream, qkvz, conv_w, history, convolved, n_tokens,
      channels, m);
  return true;
}
}
}

extern "C" bool lie_hip_qwen_dense_f16(const void* w,const void* input,float* out,
    size_t n,size_t m,size_t k,void* stream) {
  lie_qwen_f16_projection_plan p{};
  if(!w||!input||!out||!lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_DENSE_Q8,n,m,k,&p))return false;
  return lie::qwen_hip::f16_projection::DenseF16GemmOwned(w,static_cast<const __half*>(input),out,n,m,k,static_cast<hipStream_t>(stream),p);
}
extern "C" bool lie_hip_qwen_dense_f16_output_variant(bool tile128,const void* w,
    const void* input,float* out,size_t n,size_t m,size_t k,void* stream) {
  lie_qwen_f16_projection_plan p{};
  if(!w||!input||!out||reinterpret_cast<uintptr_t>(w)%2||
     reinterpret_cast<uintptr_t>(input)%16||reinterpret_cast<uintptr_t>(out)%4||
     !lie_qwen_f16_output_variant_plan_make(tile128,n,m,k,&p))return false;
  return lie::qwen_hip::f16_projection::DenseF16GemmOwned(w,
      static_cast<const __half*>(input),out,n,m,k,static_cast<hipStream_t>(stream),p);
}
extern "C" bool lie_hip_qwen_unquantized_f16(const void* w,const void* input,float* out,
    size_t n,size_t m,size_t k,void* stream) {
  lie_qwen_f16_projection_plan p{};
  if(!w||!input||!out||!lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_DENSE_HALF,n,m,k,&p))return false;
  return lie::qwen_hip::f16_projection::UnquantizedF16GemmOwned(w,static_cast<const __half*>(input),out,n,m,k,static_cast<hipStream_t>(stream),p);
}
extern "C" bool lie_hip_qwen_f16_attention(const void* w,const void* input,
    const lie_qwen_attention_projection_output* output,uint32_t n,void* stream) {
  lie_qwen_f16_projection_plan p{};
  if(!w||!input||!output||!output->q_gamma||!output->k_gamma||!output->query||!output->gate||!output->keys||!output->values||!output->position||!lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_ATTENTION,n,13312,2560,&p))return false;
  const auto& o=*output;
  return lie::qwen_hip::f16_projection::AttentionF16GemmOwned(w,static_cast<const __half*>(input),o.q_gamma,o.k_gamma,o.query,o.gate,static_cast<__half*>(o.keys),static_cast<__half*>(o.values),n,o.position,o.theta,o.eps,static_cast<hipStream_t>(stream),o.rope,p);
}
extern "C" bool lie_hip_qwen_f16_hc_mix(lie_qwen_f16_projection_kind kind,
    const void* up,const void* low_rank,const void* xn,const float* inject_w,
    float* mixed,void* mixed_half,void* mixed_q8,float* inject,uint32_t n,
    uint32_t hidden,uint32_t rank,void* stream) {
  lie_qwen_f16_projection_plan p{};
  if(!up||!low_rank||!xn||!mixed||(inject_w&&!inject)||
    (kind==LIE_QWEN_F16_HC_MIX_RAW_Q8&&!mixed_q8)||hidden!=2560||rank!=320||!lie_qwen_f16_projection_plan_make(kind,n,10240,rank,&p))return false;
  using namespace lie::qwen_hip::f16_projection;
  const auto st=static_cast<hipStream_t>(stream);
  if(p.route==LIE_QWEN_F16_MIX_Q8)
    return HcMixF16GemmOwned(up,static_cast<const __half*>(low_rank),static_cast<const __half*>(xn),inject_w,mixed,static_cast<__half*>(mixed_half),mixed_q8,inject,n,hidden,rank,st,p);
  if(p.route==LIE_QWEN_F16_MIX_RAW)
    return HcMixRawF16GemmOwned(up,static_cast<const __half*>(low_rank),static_cast<const float*>(xn),inject_w,mixed,static_cast<__half*>(mixed_half),inject,n,hidden,rank,st,p);
  if(p.route==LIE_QWEN_F16_MIX_RAW_Q8)
    return HcMixRawQ8F16GemmOwned(up,static_cast<const __half*>(low_rank),static_cast<const float*>(xn),inject_w,mixed,static_cast<__half*>(mixed_half),mixed_q8,inject,n,hidden,rank,st,p);
  return false;
}
extern "C" bool lie_hip_qwen_f16_ssm(const void* w,const void* input,const float* conv_w,
    const float* history,float* qkv,float* convolved,uint32_t n,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,void* stream) {
  return lie_hip_qwen_f16_ssm_variant(false,w,input,conv_w,history,qkv,convolved,
                                    n,m,k,channels,taps,stream);
}
extern "C" bool lie_hip_qwen_f16_ssm_variant(bool tile128,const void* w,const void* input,
    const float* conv_w,const float* history,float* qkv,float* convolved,
    uint32_t n,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,void* stream) {
  lie_qwen_f16_projection_plan p{};
  if(!w||!input||!conv_w||!history||!qkv||!convolved||channels!=10240||taps!=4||
    !lie_qwen_f16_ssm_variant_plan_make(tile128,n,m,k,&p))return false;
  return lie::qwen_hip::f16_projection::DenseF16SsmGemmOwned(w,static_cast<const __half*>(input),conv_w,history,qkv,convolved,n,m,k,channels,taps,static_cast<hipStream_t>(stream),p);
}

extern "C" bool lie_hip_qwen_f16_ssm_schedule(lie_qwen_ssm_schedule schedule,
    const void* w,const void* input,const float* conv_w,const float* history,
    float* qkv,float* convolved,uint32_t n,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,void* stream) {
  lie_qwen_f16_projection_plan p{};
  if(!w||!input||!conv_w||!history||!qkv||!convolved||channels!=10240||taps!=4||
    !lie_qwen_f16_ssm_schedule_plan_make(schedule,n,m,k,&p))return false;
  return lie::qwen_hip::f16_projection::DenseF16SsmGemmOwned(w,
      static_cast<const __half*>(input),conv_w,history,qkv,convolved,n,m,k,
      channels,taps,static_cast<hipStream_t>(stream),p);
}

extern "C" int lie_hip_qwen_ssm_operand_apply(const lie_qwen_ssm_operand_io *io,
    const lie_qwen_ssm_operand_plan *p,void *stream) {
  lie_qwen_f16_projection_plan launch{};
  if(!lie_qwen_ssm_operand_io_valid(io,p)||
     !lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_SSM,io->rows,p->m,p->k,&launch))return -1;
  lie::qwen_hip::f16_projection::DenseF16SsmGemmOwned<true>(io->operand,
    static_cast<const __half *>(io->input),io->conv_weights,io->history,
    io->qkv,io->convolved,io->rows,p->m,p->k,10240,4,
    static_cast<hipStream_t>(stream),launch);
  return hipGetLastError()==hipSuccess?0:-3;
}
