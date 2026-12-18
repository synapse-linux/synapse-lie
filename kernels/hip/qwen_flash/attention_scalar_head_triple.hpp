// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#ifndef LIE_HIP_QWEN_ATTENTION_SCALAR_HEAD_TRIPLE_HPP
#define LIE_HIP_QWEN_ATTENTION_SCALAR_HEAD_TRIPLE_HPP
#include <hip/hip_runtime.h>
#include "q8_native_math.hpp"
#include "scalar.hpp"
#include <cmath>

namespace lie::qwen_hip::attention {
namespace head_group {
constexpr std::uint32_t kDim = 256;
constexpr std::uint32_t kHeads = 24;
constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kTile = 256;
constexpr std::uint32_t kWindow = 1024;
constexpr std::uint32_t kCarry = kTile / 4;
constexpr std::uint32_t kWave = 32;
constexpr std::uint32_t kWaves = kDim / kWave;
constexpr std::uint32_t kLaneValues = kDim / kWave;

__device__ __forceinline__ uint4 ReadValuePacket(const __half* row, std::uint32_t lane) {
  return *reinterpret_cast<const uint4*>(row + lane * kLaneValues);
}

__device__ __forceinline__ void DecodeValuePacket(uint4 packet, float (&values)[kLaneValues]) {
  const auto* halves = reinterpret_cast<const __half2*>(&packet);
#pragma unroll
  for (std::uint32_t j = 0; j < kLaneValues / 2; ++j) {
    const float2 pair = __half22float2(halves[j]);
    values[j * 2] = pair.x;
    values[j * 2 + 1] = pair.y;
  }
}

__device__ __forceinline__ void LoadValues(const __half* row, std::uint32_t lane,
                                           float (&values)[kLaneValues]) {
  DecodeValuePacket(ReadValuePacket(row, lane), values);
}

// Match the scalar lane-xor tree and ordered wave reduction for each head.
template<bool Max, std::uint32_t kGroup>
__device__ __forceinline__ void Reduce(float (&values)[kGroup],
                                       float (&shared)[kGroup][kWaves],
                                       std::uint32_t lane, std::uint32_t wave) {
#pragma unroll
  for (std::uint32_t head = 0; head < kGroup; ++head) {
    for (std::uint32_t offset = kWave / 2; offset; offset >>= 1) {
      const float other = __shfl_xor(values[head], offset, kWave);
      if constexpr (Max) values[head] = fmaxf(values[head], other);
      else values[head] += other;
    }
  }
  __syncthreads();
  if (lane == 0) {
#pragma unroll
    for (std::uint32_t head = 0; head < kGroup; ++head) {
      shared[head][wave] = values[head];
    }
  }
  __syncthreads();
#pragma unroll
  for (std::uint32_t head = 0; head < kGroup; ++head) {
    float result = Max ? -INFINITY : 0.0f;
    for (std::uint32_t w = 0; w < kWaves; ++w) {
      if constexpr (Max) result = fmaxf(result, shared[head][w]);
      else result += shared[head][w];
    }
    values[head] = result;
  }
}

template<bool Max, bool Dpp, std::uint32_t kGroup>
__device__ __forceinline__ void ReduceHeadLane(float (&values)[kGroup],
                                       float (&shared)[kWaves][kGroup],
                                       std::uint32_t lane, std::uint32_t wave) {
#pragma unroll
  for (std::uint32_t head = 0; head < kGroup; ++head) {
    if constexpr (Dpp) {
      // The same lane-XOR tree, with fixed lane partners and no precision change.
      using namespace lie::qwen_hip::vector::native_q8;
      if constexpr (Max) {
        auto x = values[head];
        x = fmaxf(x, xor_lane<16>(x));
        x = fmaxf(x, xor_lane<8>(x));
        x = fmaxf(x, xor_lane<4>(x));
        x = fmaxf(x, xor_lane<2>(x));
        values[head] = fmaxf(x, xor_lane<1>(x));
      } else {
        values[head] = warp_reduce_sum<32>(values[head]);
      }
    } else {
      for (std::uint32_t offset = kWave / 2; offset; offset >>= 1) {
        const float other = __shfl_xor(values[head], offset, kWave);
        if constexpr (Max) values[head] = fmaxf(values[head], other);
        else values[head] += other;
      }
    }
  }
  if (lane == 0) {
#pragma unroll
    for (std::uint32_t head = 0; head < kGroup; ++head) {
      shared[wave][head] = values[head];
    }
  }
  __syncthreads();
  float result = Max ? -INFINITY : 0.0f;
  if (lane < kGroup) {
    for (std::uint32_t w = 0; w < kWaves; ++w) {
      if constexpr (Max) result = fmaxf(result, shared[w][lane]);
      else result += shared[w][lane];
    }
  }
#pragma unroll
  for (std::uint32_t head = 0; head < kGroup; ++head) {
    values[head] = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(result), head));
  }
}
}

// C1 prefill leaf for 24 Q heads, 2 KV heads, D256, ratio 4 and no split.
// Three neighboring Q heads consume each loaded half-precision K/V packet.
// Each head keeps its own F32 scores, softmax and ordered value sum.
__launch_bounds__(256) __global__ void AttentionScalarHeadTriple(
    const float* q, const __half* k_cache, const __half* v_cache,
    const std::uint32_t* mask, std::uint32_t mask_words, float* out,
    const std::uint32_t* start_pos) {
#include "attention_scalar_head_triple_body.inc"
}

#if defined(LIE_QWEN_ATTENTION_ORDERED_DENSE_GFX1151) && LIE_QWEN_ATTENTION_ORDERED_DENSE_GFX1151
__launch_bounds__(256) __global__ void AttentionScalarHeadTripleBitmapDpp(
    const float* q, const __half* k_cache, const __half* v_cache,
    const std::uint32_t* mask, std::uint32_t mask_words, float* out,
    const std::uint32_t* start_pos) {
#define LIE_QWEN_ATTENTION_GROUP_DPP_SCORE_SUM 1
#include "attention_scalar_head_triple_body.inc"
#undef LIE_QWEN_ATTENTION_GROUP_DPP_SCORE_SUM
}

__launch_bounds__(256) __global__ void AttentionScalarHeadTripleDenseFinalized(
    const float* q, const __half* k_cache, const __half* v_cache, float* out,
    const std::uint32_t* start_pos) {
#define LIE_QWEN_ATTENTION_GROUP_DENSE_IMPLICIT 1
#define LIE_QWEN_ATTENTION_GROUP_READLANE 1
#define LIE_QWEN_ATTENTION_GROUP_HEAD_FINALIZE 1
#include "attention_scalar_head_triple_body.inc"
#undef LIE_QWEN_ATTENTION_GROUP_HEAD_FINALIZE
#undef LIE_QWEN_ATTENTION_GROUP_READLANE
#undef LIE_QWEN_ATTENTION_GROUP_DENSE_IMPLICIT
}

#define LIE_QWEN_ATTENTION_GROUP_DENSE_IMPLICIT 1
#define LIE_QWEN_ATTENTION_GROUP_READLANE 1
#define LIE_QWEN_ATTENTION_GROUP_HEAD_FINALIZE 1
#define LIE_QWEN_ATTENTION_GROUP_FULL_TILES 1
__launch_bounds__(256) __global__ void AttentionScalarHeadTripleDenseFullTiles(
    const float* q, const __half* k_cache, const __half* v_cache, float* out,
    const std::uint32_t* start_pos) {
#include "attention_scalar_head_triple_body.inc"
}

#define LIE_QWEN_ATTENTION_GROUP_DPP_SCORE_SUM 1
__launch_bounds__(256) __global__ void AttentionScalarHeadTripleDenseDpp(
    const float* q, const __half* k_cache, const __half* v_cache, float* out,
    const std::uint32_t* start_pos) {
#include "attention_scalar_head_triple_body.inc"
}

__launch_bounds__(256) __global__ void AttentionScalarHeadQuadDenseDpp(
    const float* q, const __half* k_cache, const __half* v_cache, float* out,
    const std::uint32_t* start_pos) {
#define LIE_QWEN_ATTENTION_GROUP_FOUR 1
#include "attention_scalar_head_triple_body.inc"
#undef LIE_QWEN_ATTENTION_GROUP_FOUR
}

__launch_bounds__(256) __global__ void AttentionScalarHeadQuadScorePrefetch(
    const float* q, const __half* k_cache, const __half* v_cache, float* out,
    const std::uint32_t* start_pos) {
#define LIE_QWEN_ATTENTION_GROUP_FOUR 1
#define LIE_QWEN_ATTENTION_GROUP_SCORE_PREFETCH 1
#include "attention_scalar_head_triple_body.inc"
#undef LIE_QWEN_ATTENTION_GROUP_SCORE_PREFETCH
#undef LIE_QWEN_ATTENTION_GROUP_FOUR
}

#define LIE_QWEN_ATTENTION_GROUP_SCATTER_SCORE 1
__launch_bounds__(256) __global__ void AttentionScalarHeadQuadScatterAr(
    const float* q, const __half* k_cache, const __half* v_cache, float* out,
    const std::uint32_t* start_pos) {
#define LIE_QWEN_ATTENTION_GROUP_FOUR 1
#include "attention_scalar_head_triple_body.inc"
#undef LIE_QWEN_ATTENTION_GROUP_FOUR
}

__launch_bounds__(256) __global__ void AttentionScalarHeadQuadScatter(
    const float* q, const __half* k_cache, const __half* v_cache, float* out,
    const std::uint32_t* start_pos) {
#define LIE_QWEN_ATTENTION_GROUP_FOUR 1
#define LIE_QWEN_ATTENTION_GROUP_SCORE_PREFETCH 1
#include "attention_scalar_head_triple_body.inc"
#undef LIE_QWEN_ATTENTION_GROUP_SCORE_PREFETCH
#undef LIE_QWEN_ATTENTION_GROUP_FOUR
}
#undef LIE_QWEN_ATTENTION_GROUP_SCATTER_SCORE

__launch_bounds__(256) __global__ void AttentionScalarHeadQuadSoftmaxDpp(
    const float* q, const __half* k_cache, const __half* v_cache, float* out,
    const std::uint32_t* start_pos) {
#define LIE_QWEN_ATTENTION_GROUP_FOUR 1
#define LIE_QWEN_ATTENTION_GROUP_SCORE_PREFETCH 1
#define LIE_QWEN_ATTENTION_GROUP_DPP_SOFTMAX 1
#include "attention_scalar_head_triple_body.inc"
#undef LIE_QWEN_ATTENTION_GROUP_DPP_SOFTMAX
#undef LIE_QWEN_ATTENTION_GROUP_SCORE_PREFETCH
#undef LIE_QWEN_ATTENTION_GROUP_FOUR
}
#undef LIE_QWEN_ATTENTION_GROUP_DPP_SCORE_SUM
#undef LIE_QWEN_ATTENTION_GROUP_FULL_TILES
#undef LIE_QWEN_ATTENTION_GROUP_HEAD_FINALIZE
#undef LIE_QWEN_ATTENTION_GROUP_READLANE
#undef LIE_QWEN_ATTENTION_GROUP_DENSE_IMPLICIT
#endif

// Use the same mask order and shared-stream compaction as the two-head reader.
__launch_bounds__(256) __global__ void AttentionScalarHeadTripleCompact(
    const float* q, const __half* k_cache, const __half* v_cache,
    const std::uint32_t* mask, std::uint32_t mask_words, float* out,
    const std::uint32_t* start_pos, const std::uint32_t* compact_blocks,
    const std::uint32_t* compact_counts, std::uint32_t compact_capacity) {
#define LIE_QWEN_ATTENTION_GROUP_COMPACT 1
#include "attention_scalar_head_triple_body.inc"
#undef LIE_QWEN_ATTENTION_GROUP_COMPACT
}

// Diagnostic four-head reader. Each group still stays within one KV head.
__launch_bounds__(256) __global__ void AttentionScalarHeadQuadCompact(
    const float* q, const __half* k_cache, const __half* v_cache,
    const std::uint32_t* mask, std::uint32_t mask_words, float* out,
    const std::uint32_t* start_pos, const std::uint32_t* compact_blocks,
    const std::uint32_t* compact_counts, std::uint32_t compact_capacity) {
#define LIE_QWEN_ATTENTION_GROUP_COMPACT 1
#define LIE_QWEN_ATTENTION_GROUP_FOUR 1
#include "attention_scalar_head_triple_body.inc"
#undef LIE_QWEN_ATTENTION_GROUP_FOUR
#undef LIE_QWEN_ATTENTION_GROUP_COMPACT
}

// Four-head reader with wave-local probability broadcast.
__launch_bounds__(256) __global__ void AttentionScalarHeadQuadReadLaneProbability(
    const float* q, const __half* k_cache, const __half* v_cache,
    const std::uint32_t* mask, std::uint32_t mask_words, float* out,
    const std::uint32_t* start_pos, const std::uint32_t* compact_blocks,
    const std::uint32_t* compact_counts, std::uint32_t compact_capacity) {
#define LIE_QWEN_ATTENTION_GROUP_COMPACT 1
#define LIE_QWEN_ATTENTION_GROUP_FOUR 1
#define LIE_QWEN_ATTENTION_GROUP_READLANE 1
#include "attention_scalar_head_triple_body.inc"
#undef LIE_QWEN_ATTENTION_GROUP_READLANE
#undef LIE_QWEN_ATTENTION_GROUP_FOUR
#undef LIE_QWEN_ATTENTION_GROUP_COMPACT
}

__launch_bounds__(256) __global__ void AttentionScalarHeadQuadReadLaneHeadFinalize(
    const float* q, const __half* k_cache, const __half* v_cache,
    const std::uint32_t* mask, std::uint32_t mask_words, float* out,
    const std::uint32_t* start_pos, const std::uint32_t* compact_blocks,
    const std::uint32_t* compact_counts, std::uint32_t compact_capacity) {
#define LIE_QWEN_ATTENTION_GROUP_COMPACT 1
#define LIE_QWEN_ATTENTION_GROUP_FOUR 1
#define LIE_QWEN_ATTENTION_GROUP_READLANE 1
#define LIE_QWEN_ATTENTION_GROUP_HEAD_FINALIZE 1
#include "attention_scalar_head_triple_body.inc"
#undef LIE_QWEN_ATTENTION_GROUP_HEAD_FINALIZE
#undef LIE_QWEN_ATTENTION_GROUP_READLANE
#undef LIE_QWEN_ATTENTION_GROUP_FOUR
#undef LIE_QWEN_ATTENTION_GROUP_COMPACT
}

// Each six-head group stays within one KV head.
__launch_bounds__(256) __global__ void AttentionScalarHeadSixCompact(
    const float* q, const __half* k_cache, const __half* v_cache,
    const std::uint32_t* mask, std::uint32_t mask_words, float* out,
    const std::uint32_t* start_pos, const std::uint32_t* compact_blocks,
    const std::uint32_t* compact_counts, std::uint32_t compact_capacity) {
#define LIE_QWEN_ATTENTION_GROUP_COMPACT 1
#define LIE_QWEN_ATTENTION_GROUP_SIX 1
#include "attention_scalar_head_triple_body.inc"
#undef LIE_QWEN_ATTENTION_GROUP_SIX
#undef LIE_QWEN_ATTENTION_GROUP_COMPACT
}

__launch_bounds__(256) __global__ void AttentionScalarHeadSixReadLaneHeadFinalize(
    const float* q, const __half* k_cache, const __half* v_cache,
    const std::uint32_t* mask, std::uint32_t mask_words, float* out,
    const std::uint32_t* start_pos, const std::uint32_t* compact_blocks,
    const std::uint32_t* compact_counts, std::uint32_t compact_capacity) {
#define LIE_QWEN_ATTENTION_GROUP_COMPACT 1
#define LIE_QWEN_ATTENTION_GROUP_SIX 1
#define LIE_QWEN_ATTENTION_GROUP_READLANE 1
#define LIE_QWEN_ATTENTION_GROUP_HEAD_FINALIZE 1
#include "attention_scalar_head_triple_body.inc"
#undef LIE_QWEN_ATTENTION_GROUP_HEAD_FINALIZE
#undef LIE_QWEN_ATTENTION_GROUP_READLANE
#undef LIE_QWEN_ATTENTION_GROUP_SIX
#undef LIE_QWEN_ATTENTION_GROUP_COMPACT
}
__launch_bounds__(256) __global__ void AttentionScalarHeadQuadReadLaneHeadFinalizeWaveKeys(
    const float* q, const __half* k_cache, const __half* v_cache,
    const std::uint32_t* mask, std::uint32_t mask_words, float* out,
    const std::uint32_t* start_pos, const std::uint32_t* compact_blocks,
    const std::uint32_t* compact_counts, std::uint32_t compact_capacity) {
#define LIE_QWEN_ATTENTION_GROUP_COMPACT 1
#define LIE_QWEN_ATTENTION_GROUP_FOUR 1
#define LIE_QWEN_ATTENTION_GROUP_READLANE 1
#define LIE_QWEN_ATTENTION_GROUP_HEAD_FINALIZE 1
#define LIE_QWEN_ATTENTION_GROUP_WAVE_KEYS 1
#include "attention_scalar_head_triple_body.inc"
#undef LIE_QWEN_ATTENTION_GROUP_WAVE_KEYS
#undef LIE_QWEN_ATTENTION_GROUP_HEAD_FINALIZE
#undef LIE_QWEN_ATTENTION_GROUP_READLANE
#undef LIE_QWEN_ATTENTION_GROUP_FOUR
#undef LIE_QWEN_ATTENTION_GROUP_COMPACT
}

__launch_bounds__(256) __global__ void AttentionScalarHeadSixReadLaneHeadFinalizeWaveKeys(
    const float* q, const __half* k_cache, const __half* v_cache,
    const std::uint32_t* mask, std::uint32_t mask_words, float* out,
    const std::uint32_t* start_pos, const std::uint32_t* compact_blocks,
    const std::uint32_t* compact_counts, std::uint32_t compact_capacity) {
#define LIE_QWEN_ATTENTION_GROUP_COMPACT 1
#define LIE_QWEN_ATTENTION_GROUP_SIX 1
#define LIE_QWEN_ATTENTION_GROUP_READLANE 1
#define LIE_QWEN_ATTENTION_GROUP_HEAD_FINALIZE 1
#define LIE_QWEN_ATTENTION_GROUP_WAVE_KEYS 1
#include "attention_scalar_head_triple_body.inc"
#undef LIE_QWEN_ATTENTION_GROUP_WAVE_KEYS
#undef LIE_QWEN_ATTENTION_GROUP_HEAD_FINALIZE
#undef LIE_QWEN_ATTENTION_GROUP_READLANE
#undef LIE_QWEN_ATTENTION_GROUP_SIX
#undef LIE_QWEN_ATTENTION_GROUP_COMPACT
}
}
#endif
