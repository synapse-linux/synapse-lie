// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
  using namespace head_pair;
  const std::uint32_t row = blockIdx.y;
  const std::uint32_t head = blockIdx.x * kPair;
  const std::uint32_t kv_head = head / (kHeads / kKvHeads);
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t lane = i % kWave;
  const std::uint32_t wave = i / kWave;
  const std::uint32_t n_kv = *start_pos + row + 1;
  const std::uint32_t* words = mask ? mask + std::size_t{row} * mask_words : nullptr;
  const auto* k_head = k_cache + kv_head * kDim;
  const auto* v_head = v_cache + kv_head * kDim;
  constexpr std::size_t kKvStride = kDim * kKvHeads;
  const float scale = rsqrtf(static_cast<float>(kDim));
  const std::size_t q_base = (std::size_t{row} * kHeads + head) * kDim;

  // Query fragments are in registers before the shared rows hold weights.
  // The key publication barrier in every tile separates the two uses.
  __shared__ float weights[kPair][kTile];
  __shared__ float shared[kPair][kWaves];
  __shared__ float partial[kWaves][kDim];
  __shared__ std::uint32_t keys[kTile];
  __shared__ std::uint32_t list[kWindow + kCarry];
  __shared__ std::uint32_t wave_total[kWaves];

  weights[0][i] = q[q_base + i];
  weights[1][i] = q[q_base + kDim + i];
  __syncthreads();
  float query[kPair][kLaneValues];
#pragma unroll
  for (std::uint32_t h = 0; h < kPair; ++h) {
#pragma unroll
    for (std::uint32_t d = 0; d < kLaneValues; ++d) {
      query[h][d] = weights[h][lane * kLaneValues + d];
    }
  }
  float max[kPair] = {-INFINITY, -INFINITY};
  float sum[kPair] = {};
  float acc[kPair][kLaneValues] = {};
  const auto tile_step = [&]() {
    float score[kPair] = {-INFINITY, -INFINITY};
    for (std::uint32_t kk = 0; kk < kWave; ++kk) {
      const auto key = keys[wave * kWave + kk];
      float dot[kPair] = {};
      if (key < n_kv) {
        float packet[kLaneValues];
        LoadValues(k_head + std::size_t{key} * kKvStride, lane, packet);
        // The qualified gfx1151 scalar body reassociates this dot under
        // fast math. Bind both heads to its emitted product order explicitly.
        constexpr std::uint32_t order[] = {3, 5, 1, 6, 2, 4, 0};
#pragma unroll
        for (std::uint32_t h = 0; h < kPair; ++h) {
          dot[h] = query[h][7] * packet[7];
#pragma unroll
          for (auto d : order) {
            dot[h] = fmaf(query[h][d], packet[d], dot[h]);
          }
        }
      }
#pragma unroll
      for (std::uint32_t h = 0; h < kPair; ++h) {
        dot[h] = scalar::WaveSum(dot[h]);
        if (lane == kk) score[h] = key < n_kv ? dot[h] * scale : -INFINITY;
      }
    }
    float tile_max[kPair] = {score[0], score[1]};
    Reduce<true>(tile_max, shared, lane, wave);
    float tile_sum[kPair];
    float rescale[kPair];
#pragma unroll
    for (std::uint32_t h = 0; h < kPair; ++h) {
      const float next = fmaxf(max[h], tile_max[h]);
      rescale[h] = max[h] == -INFINITY ? 0.0f : __expf(max[h] - next);
      weights[h][i] = score[h] == -INFINITY ? 0.0f : __expf(score[h] - next);
      tile_sum[h] = weights[h][i];
      max[h] = next;
    }
    Reduce<false>(tile_sum, shared, lane, wave);
#pragma unroll
    for (std::uint32_t h = 0; h < kPair; ++h) {
      sum[h] = sum[h] * rescale[h] + tile_sum[h];
#pragma unroll
      for (std::uint32_t d = 0; d < kLaneValues; ++d) {
        acc[h][d] *= rescale[h];
      }
    }
    __syncthreads();
    for (std::uint32_t kk = 0; kk < kWave; ++kk) {
      const auto slot = wave * kWave + kk;
      const float w[kPair] = {weights[0][slot], weights[1][slot]};
      if (w[0] != 0.0f || w[1] != 0.0f) {
        float packet[kLaneValues];
        LoadValues(v_head + std::size_t{keys[slot]} * kKvStride, lane, packet);
#pragma unroll
        for (std::uint32_t h = 0; h < kPair; ++h) {
          if (w[h] != 0.0f) {
#pragma unroll
            for (std::uint32_t d = 0; d < kLaneValues; ++d) {
              acc[h][d] += w[h] * packet[d];
            }
          }
        }
      }
    }
    __syncthreads();
  };

#if defined(LIE_QWEN_HEAD_PAIR_SPLIT)
  const std::uint32_t split = blockIdx.z;
  const std::uint32_t splits = gridDim.z;
#else
  constexpr std::uint32_t split = 0;
  constexpr std::uint32_t splits = 1;
#endif
  constexpr std::uint32_t ratio = 4;
  const std::uint32_t tail_start = (n_kv / ratio) * ratio;
#if defined(LIE_QWEN_HEAD_PAIR_COMPACT)
  if (words && compact_counts[row] <= compact_capacity) {
    // At ratio 4 the native traversal carries every incomplete 64-block
    // tile until the next window. A sorted list therefore has the same
    // complete tiles, partial final tile and separate causal tail.
    constexpr std::uint32_t per_tile = kTile / ratio;
    const auto* blocks = compact_blocks + std::size_t{row} * compact_capacity;
    const std::uint32_t count = compact_counts[row];
    for (std::uint32_t tile = split * per_tile; tile < count; tile += splits * per_tile) {
      const std::uint32_t entry = tile + i / ratio;
      keys[i] = entry < count ? blocks[entry] * ratio + i % ratio : n_kv;
      __syncthreads();
      tile_step();
    }
    if (tail_start < n_kv && split == 0) {
      keys[i] = tail_start + i < n_kv ? tail_start + i : n_kv;
      __syncthreads();
      tile_step();
    }
  } else {
#include "attention_scalar_tiles.inc"
  }
#else
#include "attention_scalar_tiles.inc"
#endif
#pragma unroll
  for (std::uint32_t h = 0; h < kPair; ++h) {
    if (h != 0) __syncthreads();
#pragma unroll
    for (std::uint32_t d = 0; d < kLaneValues; ++d) {
      partial[wave][lane * kLaneValues + d] = acc[h][d];
    }
    __syncthreads();
    float result = 0.0f;
    for (std::uint32_t w = 0; w < kWaves; ++w) {
      result += partial[w][i];
    }
#if defined(LIE_QWEN_HEAD_PAIR_SPLIT)
    auto* part = partials + ((std::size_t{row} * kHeads + head + h) * splits + split) * (kDim + 2);
    part[2 + i] = result;
    if (i == 0) {
      part[0] = max[h];
      part[1] = sum[h];
    }
#else
    out[q_base + h * kDim + i] = result / sum[h];
#endif
  }
