// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#ifndef LIE_HIP_QWEN_ATTENTION_SCALAR_HEAD_PAIR_HPP
#define LIE_HIP_QWEN_ATTENTION_SCALAR_HEAD_PAIR_HPP
#include <hip/hip_runtime.h>
#include "scalar.hpp"
#include <cmath>

namespace lie::qwen_hip::attention {
namespace head_pair {
constexpr std::uint32_t kDim = 256;
constexpr std::uint32_t kHeads = 24;
constexpr std::uint32_t kKvHeads = 2;
constexpr std::uint32_t kTile = 256;
constexpr std::uint32_t kWindow = 1024;
constexpr std::uint32_t kCarry = kTile / 4;
constexpr std::uint32_t kPair = 2;
constexpr std::uint32_t kWave = 32;
constexpr std::uint32_t kWaves = kDim / kWave;
constexpr std::uint32_t kLaneValues = kDim / kWave;
static_assert(kHeads % (kPair * kKvHeads) == 0);

__device__ __forceinline__ void LoadValues(const __half* row, std::uint32_t lane,
                                           float (&values)[kLaneValues]) {
  const uint4 packet = *reinterpret_cast<const uint4*>(row + lane * kLaneValues);
  const auto* halves = reinterpret_cast<const __half2*>(&packet);
#pragma unroll
  for (std::uint32_t j = 0; j < kLaneValues / 2; ++j) {
    const float2 pair = __half22float2(halves[j]);
    values[j * 2] = pair.x;
    values[j * 2 + 1] = pair.y;
  }
}

// Match the scalar lane-xor tree and ordered wave reduction for each head.
template<bool Max>
__device__ __forceinline__ void Reduce(float (&values)[kPair],
                                       float (&shared)[kPair][kWaves],
                                       std::uint32_t lane, std::uint32_t wave) {
#pragma unroll
  for (std::uint32_t head = 0; head < kPair; ++head) {
    for (std::uint32_t offset = kWave / 2; offset; offset >>= 1) {
      const float other = __shfl_xor(values[head], offset, kWave);
      if constexpr (Max) values[head] = fmaxf(values[head], other);
      else values[head] += other;
    }
  }
  __syncthreads();
  if (lane == 0) {
#pragma unroll
    for (std::uint32_t head = 0; head < kPair; ++head) {
      shared[head][wave] = values[head];
    }
  }
  __syncthreads();
#pragma unroll
  for (std::uint32_t head = 0; head < kPair; ++head) {
    float result = Max ? -INFINITY : 0.0f;
    for (std::uint32_t w = 0; w < kWaves; ++w) {
      if constexpr (Max) result = fmaxf(result, shared[head][w]);
      else result += shared[head][w];
    }
    values[head] = result;
  }
}
}

// One workgroup compacts a query's mask into increasing block order.
// Each thread owns a mask word. Prefix sums count all bits even on overflow.
__launch_bounds__(256) __global__ void CompactHeadPairMaskRows(
    const std::uint32_t* mask, std::uint32_t pitch, const std::uint32_t* start_pos,
    std::uint32_t* output, std::uint32_t* counts, std::uint32_t capacity) {
  constexpr unsigned Wave = 32, Threads = 256, Ratio = 4;
  const unsigned row = blockIdx.x;
  const unsigned tid = threadIdx.x, lane = tid % Wave, wave = tid / Wave;
  const unsigned complete = (*start_pos + row + 1) / Ratio;
  const unsigned used_words = (complete + 31) / 32;
  const auto* words = mask + std::size_t{row} * pitch;
  auto* blocks = output + std::size_t{row} * capacity;
  __shared__ unsigned wave_totals[Threads / Wave];

  unsigned written = 0;
  for (unsigned first = 0; first < used_words; first += Threads) {
    const unsigned word_index = first + tid;
    unsigned bits = word_index < used_words ? words[word_index] : 0;
    const unsigned tail = complete % 32;
    if (tail && word_index + 1 == used_words) bits &= (1u << tail) - 1;
    const unsigned hits = __popc(bits);
    unsigned inclusive = hits;
    for (unsigned offset = 1; offset < Wave; offset <<= 1) {
      const unsigned previous = __shfl_up(inclusive, offset, Wave);
      if (lane >= offset) inclusive += previous;
    }
    if (lane == Wave - 1) wave_totals[wave] = inclusive;
    __syncthreads();
    unsigned base = 0, total = 0;
    for (unsigned w = 0; w < Threads / Wave; ++w) {
      const unsigned n = wave_totals[w];
      if (w < wave) base += n;
      total += n;
    }
    unsigned slot = written + base + inclusive - hits;
    while (bits && slot < capacity) {
      blocks[slot++] = word_index * 32 + __ffs(bits) - 1;
      bits &= bits - 1;
    }
    written += total;
    __syncthreads();
  }
  if (tid == 0) counts[row] = written;
}

// C1 prefill leaf for 24 Q heads, 2 KV heads, D256, ratio 4 and no split.
// Two neighboring Q heads consume each loaded half-precision K/V packet.
// Both heads keep their own F32 scores, softmax and ordered value sum.
__launch_bounds__(256) __global__ void AttentionScalarHeadPair(
    const float* q, const __half* k_cache, const __half* v_cache,
    const std::uint32_t* mask, std::uint32_t mask_words, float* out,
    const std::uint32_t* start_pos) {
#include "attention_scalar_head_pair_body.inc"
}

__launch_bounds__(256) __global__ void AttentionScalarHeadPairCompact(
    const float* q, const __half* k_cache, const __half* v_cache,
    const std::uint32_t* mask, std::uint32_t mask_words, float* out,
    const std::uint32_t* start_pos, const std::uint32_t* compact_blocks,
    const std::uint32_t* compact_counts, std::uint32_t compact_capacity) {
#define LIE_QWEN_HEAD_PAIR_COMPACT 1
#include "attention_scalar_head_pair_body.inc"
#undef LIE_QWEN_HEAD_PAIR_COMPACT
}

__launch_bounds__(256) __global__ void AttentionScalarCompactPairedSplits(
    const float* q, const __half* k_cache, const __half* v_cache, const std::uint32_t* mask,
    std::uint32_t mask_words, float* partials, const std::uint32_t* start_pos,
    const std::uint32_t* compact_blocks, const std::uint32_t* compact_counts,
    std::uint32_t compact_capacity) {
#define LIE_QWEN_HEAD_PAIR_COMPACT 1
#define LIE_QWEN_HEAD_PAIR_SPLIT 1
#include "attention_scalar_head_pair_body.inc"
#undef LIE_QWEN_HEAD_PAIR_SPLIT
#undef LIE_QWEN_HEAD_PAIR_COMPACT
}
}
#endif
