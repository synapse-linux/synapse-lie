// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Ordered K32 updates and HC compiler boundaries are preserved.
#include "lie/hip_qwen_q8_gemm.h"
#include "lie/qwen_gemm.h"
#include "q8_math.hpp"
#include "q8_wave64.hpp"
#include "q8_layout.hpp"
#include "scalar.hpp"
#include <type_traits>
namespace lie::qwen_hip::q8_gemm {
using namespace q8_math;
using namespace q8_layout;
using scalar::kThreads;
using scalar::SiluF;
namespace {
__device__ __forceinline__ float HcScaledSilu(float value) {
  float scaled = value * 0.25F;
  asm volatile("" : "+v"(scaled));
  float result = SiluF(scaled);
  asm volatile("" : "+v"(result));
  return result;
}

template<int BM, int BN, int BK, int WM, int WN, bool kHcDown = false>
__launch_bounds__(256) __global__ void W8A8BlockedWmmaGEMMKernel(
    const void* __restrict__ w, const void* __restrict__ x_blocks,
    std::conditional_t<kHcDown, __half, float>* __restrict__ y,
    std::size_t batch, std::size_t m, std::size_t k) {
  static_assert(WM * WN == 8, "256 threads is 8 waves");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  static_assert(BN / 16 <= 8,
                "the activation stage assigns one wave per token subtile");
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;

  // One LDS plane: codes and scales of both operands; the epilogue reuses
  // the first 16 KB to transpose 16 x 32 result tiles per wave.
  constexpr int kABytes = BK * kRowTiles * 32 * 16;
  constexpr int kDwBytes = BK * kRowTiles * 16 * 4;
  constexpr int kBBytes = BK * kTokTiles * 32 * 16;
  constexpr int kDxBytes = BK * kTokTiles * 16 * 4;
  constexpr int kLdsBytes = kABytes + kDwBytes + kBBytes + kDxBytes;
  static_assert(kLdsBytes >= 8 * 512 * 4, "epilogue transposes 16 KB");
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_a = reinterpret_cast<int32x4_t(*)[kRowTiles][32]>(lds);
  auto* s_dw = reinterpret_cast<float (*)[kRowTiles][16]>(lds + kABytes);
  auto* s_b =
      reinterpret_cast<int32x4_t(*)[kTokTiles][32]>(lds + kABytes + kDwBytes);
  auto* s_dx = reinterpret_cast<float (*)[kTokTiles][16]>(lds + kABytes +
                                                          kDwBytes + kBBytes);

  const auto* w_blocks = static_cast<const Q8_0Block*>(w);
  const std::size_t num_blocks = k / 32;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;

  const std::size_t r_block = static_cast<std::size_t>(blockIdx.y) * BM;
  const std::size_t t_block = static_cast<std::size_t>(blockIdx.x) * BN;
  const std::size_t tt_block = t_block / kQ8ActTileTokens;

  float acc[kWaveRowTiles][kWaveTokTiles][8];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        acc[i][j][l] = 0.0F;
      }
    }
  }

  // Staging registers for the next K stage, fetched one stage ahead so the
  // scattered 34-byte block reads overlap the WMMA work.
  constexpr int kPrefetch = (BM * BK) / 256;
  int32x4_t r_q0[kPrefetch];
  int32x4_t r_q1[kPrefetch];
  float r_dw[kPrefetch];
  int32x4_t r_b[BK];
  float r_dx[BK];
  const int b_tile = wave_id;  // one wave per token subtile

  const int num_kb = static_cast<int>(num_blocks);
  const int m_i = static_cast<int>(m);
  const Q8_0Block* w_row[kPrefetch];
  float row_live[kPrefetch];
#pragma unroll
  for (int p = 0; p < kPrefetch; ++p) {
    const int r = static_cast<int>(r_block) + (((p * 256) + tid) / BK);
    const int r_clamped = (r < m_i) ? r : (m_i - 1);
    w_row[p] = w_blocks + (static_cast<std::size_t>(r_clamped) * num_blocks);
    row_live[p] = (r < m_i) ? 1.0F : 0.0F;
  }
  const auto* b_base = static_cast<const std::int8_t*>(x_blocks) +
                       ((tt_block + static_cast<std::size_t>(b_tile)) *
                        num_blocks * kQ8ActTileBytes);
  const bool b_live = b_tile < kTokTiles;

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
      const Q8_0Block& blk = w_row[p][kb_clamped];
      __builtin_memcpy(&r_q0[p], blk.qs + 0, 16);
      __builtin_memcpy(&r_q1[p], blk.qs + 16, 16);
      r_dw[p] = __half2float(blk.d) * ((kb < num_kb) ? row_live[p] : 0.0F);
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        const int kb = kb0 + i;
        const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
        const auto* tile =
            b_base + (static_cast<std::size_t>(kb_clamped) * kQ8ActTileBytes);
        r_b[i] = reinterpret_cast<const int32x4_t*>(tile)[lane_id];
        r_dx[i] = ((kb < num_kb) ? 1.0F : 0.0F) *
                  reinterpret_cast<const float*>(
                      tile + kQ8ActScaleOffset)[lane_id & 15];
      }
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int idx = (p * 256) + tid;
      const int rr = idx / BK;
      const int kk = idx % BK;
      const int rs = rr / 16;
      const int rl = rr % 16;
      s_a[kk][rs][rl] = r_q0[p];
      s_a[kk][rs][16 + rl] = r_q1[p];
      s_dw[kk][rs][(rl % 2 == 0) ? (rl / 2) : (8 + (rl / 2))] = r_dw[p];
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        s_b[i][b_tile][lane_id] = r_b[i];
        if (lane_id < 16) {
          s_dx[i][b_tile][lane_id] = r_dx[i];
        }
      }
    }
  };

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }

#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      int32x4_t a0[kWaveRowTiles];
      int32x4_t a1[kWaveRowTiles];
      float dw[kWaveRowTiles][8];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int rs = (wave_row * kWaveRowTiles) + i;
        a0[i] = s_a[kb][rs][sub_lane];
        a1[i] = s_a[kb][rs][16 + sub_lane];
        const float4 lo =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][half_id * 8]);
        const float4 up =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][(half_id * 8) + 4]);
        dw[i][0] = lo.x;
        dw[i][1] = lo.y;
        dw[i][2] = lo.z;
        dw[i][3] = lo.w;
        dw[i][4] = up.x;
        dw[i][5] = up.y;
        dw[i][6] = up.z;
        dw[i][7] = up.w;
      }
      // Token-tile operands are read one tile at a time to keep the live
      // register set small enough for the BK=2 stage.
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int ts = (wave_tok * kWaveTokTiles) + j;
        const int32x4_t b0 = s_b[kb][ts][sub_lane];
        const int32x4_t b1 = s_b[kb][ts][16 + sub_lane];
        const float dx = s_dx[kb][ts][sub_lane];
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};
          c = WmmaI8(a0[i], b0, c);
          c = WmmaI8(a1[i], b1, c);
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            acc[i][j][l] += (dw[i][l] * dx) * static_cast<float>(c[l]);
          }
        }
      }
#if __clang_major__ >= 23
      // LLVM 23 hoists the next K block's operands above this one's WMMAs,
      // which spills registers on gfx1151. ROCm 7.2.3 (LLVM 22) does not, and
      // the fence costs it about 3%.
      __builtin_amdgcn_sched_barrier(0);
#endif
    }
    __syncthreads();
  }

  // Transpose the result through LDS, two row tiles at a time, so every
  // global store covers 32 consecutive rows of one token: a full 128-byte
  // line (half lines cost a read-modify-write on the fabric).
  __syncthreads();
  constexpr unsigned kOutputStride = kHcDown ? 36 : 32;
  static_assert(8 * 16 * kOutputStride * sizeof(float) <= sizeof(lds));
  float* tile_scratch =
      reinterpret_cast<float*>(lds) + wave_id * 16 * kOutputStride;
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; i += 2) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
      // scratch[token][row] over 16 tokens x 32 rows.
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[(sub_lane * kOutputStride) + (2 * l) + half_id] =
            acc[i][j][l];
        tile_scratch[(sub_lane * kOutputStride) + 16 + (2 * l) + half_id] =
            acc[i + 1][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t r0 =
          r_block +
          static_cast<std::size_t>((((wave_row * kWaveRowTiles) + i) * 16));
      const std::size_t t0 =
          t_block +
          static_cast<std::size_t>((((wave_tok * kWaveTokTiles) + j) * 16));
      // Lane pair (2p, 2p + 1) stores token p's 32 rows as eight float4.
      const int tok_l = lane_id >> 1;
      const int row_l = (lane_id & 1) * 16;
      const std::size_t tok = t0 + static_cast<std::size_t>(tok_l);
      const auto* src = reinterpret_cast<const float4*>(
          tile_scratch + (tok_l * kOutputStride) + row_l);
      if (tok < batch && r0 + 32 <= m) {
        if constexpr (kHcDown) {
          auto* dst = y + tok * m + r0 + static_cast<std::size_t>(row_l);
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float4 v = src[q];
            *reinterpret_cast<__half2*>(dst + 4 * q) =
                __floats2half2_rn(HcScaledSilu(v.x), HcScaledSilu(v.y));
            *reinterpret_cast<__half2*>(dst + 4 * q + 2) =
                __floats2half2_rn(HcScaledSilu(v.z), HcScaledSilu(v.w));
          }
        } else {
          auto* dst = reinterpret_cast<float4*>(
              y + (tok * m) + r0 + static_cast<std::size_t>(row_l));
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            dst[q] = src[q];
          }
        }
      } else if (tok < batch) {
#pragma unroll
        for (int q = 0; q < 16; ++q) {
          const std::size_t r = r0 + static_cast<std::size_t>(row_l + q);
          if (r < m) {
            const float value =
                tile_scratch[(tok_l * kOutputStride) + row_l + q];
            if constexpr (kHcDown)
              y[(tok * m) + r] = __float2half_rn(HcScaledSilu(value));
            else
              y[(tok * m) + r] = value;
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

// SPDX-License-Identifier: MIT
// Derived from the pinned Gufo W8A8 kernel; ordered K32 arithmetic retained.
template<int BM, int BN, int BK, int WM, int WN, bool kRegisterSwiGLU = false>
__launch_bounds__(256) __global__
    void SharedQ8PairKernel(const void* __restrict__ gate,
                            const void* __restrict__ up,
                            const void* __restrict__ x_blocks,
                            __half* __restrict__ y, std::size_t batch,
                            std::size_t m, std::size_t k) {
  static_assert(WM * WN == 8, "256 threads is 8 waves");
  static_assert(BM % (16 * WM) == 0 && BN % (16 * WN) == 0);
  static_assert(BN / 16 <= 8,
                "the activation stage assigns one wave per token subtile");
  constexpr int kRowTiles = BM / 16;
  constexpr int kTokTiles = BN / 16;
  constexpr int kWaveRowTiles = kRowTiles / WM;
  constexpr int kWaveTokTiles = kTokTiles / WN;

  // One LDS plane: codes and scales of both operands; the epilogue reuses
  // the first 16 KB to transpose 16 x 32 result tiles per wave.
  constexpr int kABytes = BK * kRowTiles * 32 * 16;
  constexpr int kDwBytes = BK * kRowTiles * 16 * 4;
  constexpr int kBBytes = BK * kTokTiles * 32 * 16;
  constexpr int kDxBytes = BK * kTokTiles * 16 * 4;
  constexpr int kLdsBytes = kABytes + kDwBytes + kBBytes + kDxBytes;
  static_assert(kLdsBytes >= 8 * 512 * 4, "epilogue transposes 16 KB");
  static_assert(kWaveRowTiles % 2 == 0, "the epilogue pairs row tiles");
  __shared__ __attribute__((aligned(16))) std::uint8_t lds[kLdsBytes];
  auto* s_a = reinterpret_cast<int32x4_t(*)[kRowTiles][32]>(lds);
  auto* s_dw = reinterpret_cast<float (*)[kRowTiles][16]>(lds + kABytes);
  auto* s_b =
      reinterpret_cast<int32x4_t(*)[kTokTiles][32]>(lds + kABytes + kDwBytes);
  auto* s_dx = reinterpret_cast<float (*)[kTokTiles][16]>(lds + kABytes +
                                                          kDwBytes + kBBytes);

  const auto* gate_blocks = static_cast<const Q8_0Block*>(gate);
  const auto* up_blocks = static_cast<const Q8_0Block*>(up);
  static_assert(kWaveRowTiles == 2, "one gate/up row-tile pair per wave");
  const std::size_t num_blocks = k / 32;

  const int tid = static_cast<int>(threadIdx.x);
  const int wave_id = tid >> 5;
  const int lane_id = tid & 31;
  const int sub_lane = lane_id & 15;
  const int half_id = lane_id >> 4;
  const int wave_row = wave_id / WN;
  const int wave_tok = wave_id % WN;

  const std::size_t r_block = static_cast<std::size_t>(blockIdx.y) * (BM / 2);
  const std::size_t t_block = static_cast<std::size_t>(blockIdx.x) * BN;
  const std::size_t tt_block = t_block / kQ8ActTileTokens;

  float acc[kWaveRowTiles][kWaveTokTiles][8];
#pragma unroll
  for (int i = 0; i < kWaveRowTiles; ++i) {
#pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
#pragma unroll
      for (int l = 0; l < 8; ++l) {
        acc[i][j][l] = 0.0F;
      }
    }
  }

  // Staging registers for the next K stage, fetched one stage ahead so the
  // scattered 34-byte block reads overlap the WMMA work.
  constexpr int kPrefetch = (BM * BK) / 256;
  int32x4_t r_q0[kPrefetch];
  int32x4_t r_q1[kPrefetch];
  float r_dw[kPrefetch];
  int32x4_t r_b[BK];
  float r_dx[BK];
  const int b_tile = wave_id;  // one wave per token subtile

  const int num_kb = static_cast<int>(num_blocks);
  const int m_i = static_cast<int>(m);
  const Q8_0Block* w_row[kPrefetch];
  float row_live[kPrefetch];
#pragma unroll
  for (int p = 0; p < kPrefetch; ++p) {
    const int packed_row = ((p * 256) + tid) / BK;
    const int row_tile = packed_row / 16;
    const int r =
        static_cast<int>(r_block) + (row_tile / 2) * 16 + packed_row % 16;
    const int r_clamped = (r < m_i) ? r : (m_i - 1);
    const auto* weights = (row_tile & 1) ? up_blocks : gate_blocks;
    w_row[p] = weights + (static_cast<std::size_t>(r_clamped) * num_blocks);
    row_live[p] = (r < m_i) ? 1.0F : 0.0F;
  }
  const auto* b_base = static_cast<const std::int8_t*>(x_blocks) +
                       ((tt_block + static_cast<std::size_t>(b_tile)) *
                        num_blocks * kQ8ActTileBytes);
  const bool b_live = b_tile < kTokTiles;

  const auto fetch_stage = [&](int kb0) {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int kb = kb0 + (((p * 256) + tid) % BK);
      const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
      const Q8_0Block& blk = w_row[p][kb_clamped];
      __builtin_memcpy(&r_q0[p], blk.qs + 0, 16);
      __builtin_memcpy(&r_q1[p], blk.qs + 16, 16);
      r_dw[p] = __half2float(blk.d) * ((kb < num_kb) ? row_live[p] : 0.0F);
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        const int kb = kb0 + i;
        const int kb_clamped = (kb < num_kb) ? kb : (num_kb - 1);
        const auto* tile =
            b_base + (static_cast<std::size_t>(kb_clamped) * kQ8ActTileBytes);
        r_b[i] = reinterpret_cast<const int32x4_t*>(tile)[lane_id];
        r_dx[i] = ((kb < num_kb) ? 1.0F : 0.0F) *
                  reinterpret_cast<const float*>(
                      tile + kQ8ActScaleOffset)[lane_id & 15];
      }
    }
  };

  const auto commit_stage = [&]() {
#pragma unroll
    for (int p = 0; p < kPrefetch; ++p) {
      const int idx = (p * 256) + tid;
      const int rr = idx / BK;
      const int kk = idx % BK;
      const int rs = rr / 16;
      const int rl = rr % 16;
      s_a[kk][rs][rl] = r_q0[p];
      s_a[kk][rs][16 + rl] = r_q1[p];
      s_dw[kk][rs][(rl % 2 == 0) ? (rl / 2) : (8 + (rl / 2))] = r_dw[p];
    }
    if (b_live) {
#pragma unroll
      for (int i = 0; i < BK; ++i) {
        s_b[i][b_tile][lane_id] = r_b[i];
        if (lane_id < 16) {
          s_dx[i][b_tile][lane_id] = r_dx[i];
        }
      }
    }
  };

  fetch_stage(0);
  for (int kb0 = 0; kb0 < num_kb; kb0 += BK) {
    commit_stage();
    __syncthreads();
    if (kb0 + BK < num_kb) {
      fetch_stage(kb0 + BK);
    }

#pragma unroll
    for (int kb = 0; kb < BK; ++kb) {
      int32x4_t a0[kWaveRowTiles];
      int32x4_t a1[kWaveRowTiles];
      float dw[kWaveRowTiles][8];
#pragma unroll
      for (int i = 0; i < kWaveRowTiles; ++i) {
        const int rs = (wave_row * kWaveRowTiles) + i;
        a0[i] = s_a[kb][rs][sub_lane];
        a1[i] = s_a[kb][rs][16 + sub_lane];
        const float4 lo =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][half_id * 8]);
        const float4 up =
            *reinterpret_cast<const float4*>(&s_dw[kb][rs][(half_id * 8) + 4]);
        dw[i][0] = lo.x;
        dw[i][1] = lo.y;
        dw[i][2] = lo.z;
        dw[i][3] = lo.w;
        dw[i][4] = up.x;
        dw[i][5] = up.y;
        dw[i][6] = up.z;
        dw[i][7] = up.w;
      }
      // Token-tile operands are read one tile at a time to keep the live
      // register set small enough for the BK=2 stage.
#pragma unroll
      for (int j = 0; j < kWaveTokTiles; ++j) {
        const int ts = (wave_tok * kWaveTokTiles) + j;
        const int32x4_t b0 = s_b[kb][ts][sub_lane];
        const int32x4_t b1 = s_b[kb][ts][16 + sub_lane];
        const float dx = s_dx[kb][ts][sub_lane];
#pragma unroll
        for (int i = 0; i < kWaveRowTiles; ++i) {
          int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};
          c = WmmaI8(a0[i], b0, c);
          c = WmmaI8(a1[i], b1, c);
#pragma unroll
          for (int l = 0; l < 8; ++l) {
            acc[i][j][l] += (dw[i][l] * dx) * static_cast<float>(c[l]);
          }
        }
      }
#if __clang_major__ >= 23
      // LLVM 23 hoists the next K block's operands above this one's WMMAs,
      // which spills registers on gfx1151. ROCm 7.2.3 (LLVM 22) does not, and
      // the fence costs it about 3%.
      __builtin_amdgcn_sched_barrier(0);
#endif
    }
    __syncthreads();
  }

  if constexpr (kRegisterSwiGLU) {
    __syncthreads();
    auto* tile_scratch = reinterpret_cast<__half*>(lds) + wave_id * 16 * 16;
  #pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
  #pragma unroll
      for (int l = 0; l < 8; ++l) {
        const float value = SiluF(acc[0][j][l]) * acc[1][j][l];
        tile_scratch[sub_lane * 16 + 2 * l + half_id] = __float2half_rn(value);
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t tok = t_block + (wave_tok * kWaveTokTiles + j) * 16 + (lane_id >> 1);
      const std::size_t r = r_block + wave_row * 16 + (lane_id & 1) * 8;
      const int flat = (lane_id >> 1) * 16 + (lane_id & 1) * 8;
      if (tok < batch) {
  #pragma unroll
        for (int q = 0; q < 2; ++q) {
          const std::size_t row = r + q * 4;
          const auto* result = tile_scratch + flat + q * 4;
          if (row + 4 <= m && m % 4 == 0 &&
              reinterpret_cast<std::uintptr_t>(y) % 8 == 0) {
            *reinterpret_cast<__half2*>(y + tok * m + row) =
                *reinterpret_cast<const __half2*>(result);
            *reinterpret_cast<__half2*>(y + tok * m + row + 2) =
                *reinterpret_cast<const __half2*>(result + 2);
          } else {
  #pragma unroll
            for (int v = 0; v < 4; ++v)
              if (row + v < m)
                y[tok * m + row + v] = result[v];
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  } else {
    // Keep the original F32 transpose before applying rounded SwiGLU.
    // Gate/up occupy the two halves of one token's 32-float scratch row.
    // Each wave retains its own scratch; no cross-wave reduction.
    __syncthreads();
    auto* tile_scratch = reinterpret_cast<float*>(lds) + wave_id * 16 * 32;
  #pragma unroll
    for (int j = 0; j < kWaveTokTiles; ++j) {
  #pragma unroll
      for (int l = 0; l < 8; ++l) {
        tile_scratch[sub_lane * 32 + 2 * l + half_id] = acc[0][j][l];
        tile_scratch[sub_lane * 32 + 16 + 2 * l + half_id] = acc[1][j][l];
      }
      __builtin_amdgcn_wave_barrier();
      const std::size_t r0 = r_block + wave_row * 16;
      const std::size_t t0 = t_block + (wave_tok * kWaveTokTiles + j) * 16;
      const std::size_t tok = t0 + (lane_id >> 1);
      const std::size_t r = r0 + (lane_id & 1) * 8;
      const int flat = (lane_id >> 1) * 32 + (lane_id & 1) * 8;
      if (tok < batch) {
  #pragma unroll
        for (int q = 0; q < 2; ++q) {
          const float4 g =
              *reinterpret_cast<const float4*>(tile_scratch + flat + q * 4);
          const float4 u =
              *reinterpret_cast<const float4*>(tile_scratch + flat + 16 + q * 4);
          const __half2 lo =
              __floats2half2_rn(SiluF(g.x) * u.x, SiluF(g.y) * u.y);
          const __half2 hi =
              __floats2half2_rn(SiluF(g.z) * u.z, SiluF(g.w) * u.w);
          const std::size_t row = r + q * 4;
          if (row + 4 <= m && m % 4 == 0 &&
              reinterpret_cast<std::uintptr_t>(y) % 8 == 0) {
            *reinterpret_cast<__half2*>(y + tok * m + row) = lo;
            *reinterpret_cast<__half2*>(y + tok * m + row + 2) = hi;
          } else {
            __half values[4];
            __builtin_memcpy(values, &lo, 4);
            __builtin_memcpy(values + 2, &hi, 4);
  #pragma unroll
            for (int v = 0; v < 4; ++v)
              if (row + v < m)
                y[tok * m + row + v] = values[v];
          }
        }
      }
      __builtin_amdgcn_wave_barrier();
    }
  }
}

}
}
extern "C" bool lie_hip_qwen_w8a8_gemm(const void* w,const void* x,float* out,
    size_t batch,size_t m,size_t k,void* stream) {
  lie_qwen_q8_gemm_plan p{};
  if(!w||!x||!out||!lie_qwen_q8_gemm_plan_make(LIE_QWEN_Q8_GEMM,batch,m,k,&p))return false;
  if(p.route==LIE_QWEN_Q8_WAVE64){lie_hip_qwen_w8a8_wave64(w,x,out,batch,m,k,stream);return true;}
  using namespace lie::qwen_hip::q8_gemm;
  const dim3 grid(p.grid_x,p.grid_y);
  const auto st=static_cast<hipStream_t>(stream);
  if(p.route==LIE_QWEN_Q8_NARROW)
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<64,128,4,2,4>),grid,dim3(kThreads),0,st,w,x,out,batch,m,k);
  else if(p.route==LIE_QWEN_Q8_WIDE)
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<128,128,2,4,2>),grid,dim3(kThreads),0,st,w,x,out,batch,m,k);
  else
    hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<128,64,4,4,2>),grid,dim3(kThreads),0,st,w,x,out,batch,m,k);
  return true;
}
extern "C" bool lie_hip_qwen_hc_down_q8_half(const void* w,const void* x,void* out,
    uint32_t batch,void* stream) {
  lie_qwen_q8_gemm_plan p{};
  if(!w||!x||!out||!lie_qwen_q8_gemm_plan_make(LIE_QWEN_Q8_HC_DOWN,batch,320,10240,&p))return false;
  using namespace lie::qwen_hip::q8_gemm;
  hipLaunchKernelGGL((W8A8BlockedWmmaGEMMKernel<64,128,4,2,4,true>),dim3(p.grid_x,p.grid_y),
    dim3(kThreads),0,static_cast<hipStream_t>(stream),w,x,static_cast<__half*>(out),batch,320,10240);
  return true;
}
static bool SharedQ8Pair(const void* gate,const void* up,const void* x,
    void* out,uint32_t batch,size_t m,size_t k,void* stream,bool register_swiglu) {
  lie_qwen_q8_gemm_plan p{};
  if(!gate||!up||!x||!out||!lie_qwen_q8_gemm_plan_make(LIE_QWEN_Q8_SHARED_PAIR,batch,m,k,&p))return false;
  using namespace lie::qwen_hip::q8_gemm;
#if LIE_QWEN_HC_Q4_RESIDUAL_ENABLED
  if (register_swiglu) {
    hipLaunchKernelGGL((SharedQ8PairKernel<128,128,2,4,2,true>),
        dim3(p.grid_x,p.grid_y),dim3(kThreads),0,static_cast<hipStream_t>(stream),
        gate,up,x,static_cast<__half*>(out),batch,m,k);
    return hipGetLastError()==hipSuccess;
  }
#else
  if (register_swiglu) return false;
#endif
  hipLaunchKernelGGL((SharedQ8PairKernel<128,128,2,4,2>),dim3(p.grid_x,p.grid_y),dim3(kThreads),0,
    static_cast<hipStream_t>(stream),gate,up,x,static_cast<__half*>(out),batch,m,k);
  return hipGetLastError()==hipSuccess;
}

extern "C" bool lie_hip_qwen_shared_q8_pair_half(const void* gate,const void* up,const void* x,
    void* out,uint32_t batch,size_t m,size_t k,void* stream) {
  return SharedQ8Pair(gate,up,x,out,batch,m,k,stream,false);
}

extern "C" bool lie_hip_qwen_q4_shared_q8_pair_half(const void* gate,const void* up,const void* x,
    void* out,uint32_t batch,size_t m,size_t k,void* stream) {
  if (batch!=2048 || m!=640 || k!=2560) return false;
  return SharedQ8Pair(gate,up,x,out,batch,m,k,stream,true);
}
