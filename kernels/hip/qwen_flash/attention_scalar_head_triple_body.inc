// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
  using namespace head_group;
#if defined(LIE_QWEN_ATTENTION_GROUP_SIX)
  constexpr std::uint32_t kGroup = 6;
#elif defined(LIE_QWEN_ATTENTION_GROUP_FOUR)
  constexpr std::uint32_t kGroup = 4;
#else
  constexpr std::uint32_t kGroup = 3;
#endif
  static_assert(kHeads % (kGroup * kKvHeads) == 0);
  const std::uint32_t row = blockIdx.y;
  const std::uint32_t head = blockIdx.x * kGroup;
  const std::uint32_t kv_head = head / (kHeads / kKvHeads);
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t lane = i % kWave;
  const std::uint32_t wave = i / kWave;
  const std::uint32_t n_kv = *start_pos + row + 1;
#if !defined(LIE_QWEN_ATTENTION_GROUP_DENSE_IMPLICIT)
  const std::uint32_t* words = mask ? mask + std::size_t{row} * mask_words : nullptr;
#endif
  const auto* k_head = k_cache + kv_head * kDim;
  const auto* v_head = v_cache + kv_head * kDim;
  constexpr std::size_t kKvStride = kDim * kKvHeads;
  const float scale = rsqrtf(static_cast<float>(kDim));
  const std::size_t q_base = (std::size_t{row} * kHeads + head) * kDim;

  // Query fragments are in registers before the shared rows hold weights.
  // The first max reduction synchronizes their readers before reuse.
  __shared__ float weights[kGroup][kTile];
#if defined(LIE_QWEN_ATTENTION_GROUP_HEAD_FINALIZE)
  __shared__ float shared[kWaves][kGroup];
  __shared__ float sum_shared[kWaves][kGroup];
#else
  __shared__ float shared[kGroup][kWaves];
#endif
  __shared__ float partial[kWaves][kDim];
#if !defined(LIE_QWEN_ATTENTION_GROUP_DENSE_IMPLICIT)
  __shared__ std::uint32_t keys[kTile];
  __shared__ std::uint32_t list[kWindow + kCarry];
  __shared__ std::uint32_t wave_total[kWaves];
#endif

#pragma unroll
  for (std::uint32_t h = 0; h < kGroup; ++h) {
    weights[h][i] = q[q_base + h * kDim + i];
  }
  __syncthreads();
  float query[kGroup][kLaneValues];
#pragma unroll
  for (std::uint32_t h = 0; h < kGroup; ++h) {
#pragma unroll
    for (std::uint32_t d = 0; d < kLaneValues; ++d) {
      query[h][d] = weights[h][lane * kLaneValues + d];
    }
  }
#if defined(LIE_QWEN_ATTENTION_GROUP_SIX)
  float max[kGroup] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
#elif defined(LIE_QWEN_ATTENTION_GROUP_FOUR)
  float max[kGroup] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
#else
  float max[kGroup] = {-INFINITY, -INFINITY, -INFINITY};
#endif
  float sum[kGroup] = {};
  float acc[kGroup][kLaneValues] = {};
#ifdef LIE_QWEN_ATTENTION_GROUP_WAVE_KEYS
  const auto step = [&]<bool WaveKeys>(std::uint32_t lane_key)
      __attribute__((always_inline)) {
    const auto key_at = [&](std::uint32_t key_lane) {
      if constexpr (WaveKeys) {
        return static_cast<std::uint32_t>(
            __builtin_amdgcn_readlane(static_cast<int>(lane_key), key_lane));
      } else {
        return keys[wave * kWave + key_lane];
      }
    };
#elif defined(LIE_QWEN_ATTENTION_GROUP_DENSE_IMPLICIT)
#if defined(LIE_QWEN_ATTENTION_GROUP_FULL_TILES)
  const auto tile_step = [&]<bool full_tile>(std::uint32_t tile) {
#else
  const auto tile_step = [&](std::uint32_t tile) {
    constexpr bool full_tile = false;
#endif
    const auto dense_key = [&](std::uint32_t key_lane) {
      const std::uint32_t key = tile + wave * kWave + key_lane;
      return full_tile || key < n_kv ? key : n_kv;
    };
#else
  const auto tile_step = [&]() {
#endif
#if defined(LIE_QWEN_ATTENTION_GROUP_SIX)
    float score[kGroup] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY, -INFINITY};
#elif defined(LIE_QWEN_ATTENTION_GROUP_FOUR)
    float score[kGroup] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
#else
    float score[kGroup] = {-INFINITY, -INFINITY, -INFINITY};
#endif
#if defined(LIE_QWEN_ATTENTION_GROUP_SCORE_PREFETCH)
    uint4 next_key{};
    if constexpr (full_tile) {
      next_key = ReadValuePacket(k_head + std::size_t{dense_key(0)} * kKvStride, lane);
    }
#endif
    for (std::uint32_t kk = 0; kk < kWave; ++kk) {
#ifdef LIE_QWEN_ATTENTION_GROUP_WAVE_KEYS
      const auto key = key_at(kk);
#elif defined(LIE_QWEN_ATTENTION_GROUP_DENSE_IMPLICIT)
      const auto key = dense_key(kk);
#else
      const auto key = keys[wave * kWave + kk];
#endif
#if defined(LIE_QWEN_ATTENTION_GROUP_FULL_TILES)
      const bool valid_key = full_tile || key < n_kv;
#else
      const bool valid_key = key < n_kv;
#endif
      float dot[kGroup] = {};
      if (valid_key) {
        float packet[kLaneValues];
#if defined(LIE_QWEN_ATTENTION_GROUP_SCORE_PREFETCH)
        if constexpr (full_tile) {
          const uint4 current_key = next_key;
          if (kk + 1 < kWave) {
            next_key = ReadValuePacket(k_head + std::size_t{dense_key(kk + 1)} * kKvStride, lane);
          }
          DecodeValuePacket(current_key, packet);
        } else {
          LoadValues(k_head + std::size_t{key} * kKvStride, lane, packet);
        }
#else
        LoadValues(k_head + std::size_t{key} * kKvStride, lane, packet);
#endif
        // The qualified gfx1151 scalar body reassociates this dot under
        // fast math. Bind each head to its emitted product order explicitly.
        constexpr std::uint32_t order[] = {3, 5, 1, 6, 2, 4, 0};
#pragma unroll
        for (std::uint32_t h = 0; h < kGroup; ++h) {
          dot[h] = query[h][7] * packet[7];
#pragma unroll
          for (auto d : order) {
            dot[h] = fmaf(query[h][d], packet[d], dot[h]);
          }
        }
      }
#if defined(LIE_QWEN_ATTENTION_GROUP_SCATTER_SCORE)
      static_assert(kGroup == 4 && kWave == 32);
      // One octet completes one head. Its four registers hold four key octets.
      const float reduced = lie::qwen_hip::vector::native_q8::scatter_reduce_sum<4>(dot, lane);
#pragma unroll
      for (std::uint32_t part = 0; part < kGroup; ++part) {
        if (kk == part * 8 + (lane & 7)) score[part] = valid_key ? reduced * scale : -INFINITY;
      }
#else
#pragma unroll
      for (std::uint32_t h = 0; h < kGroup; ++h) {
#if defined(LIE_QWEN_ATTENTION_GROUP_DPP_SCORE_SUM)
        // The native helper preserves XOR offsets 16, 8, 4, 2, 1 in F32.
        dot[h] = lie::qwen_hip::vector::native_q8::warp_reduce_sum<32>(dot[h]);
#else
        dot[h] = scalar::WaveSum(dot[h]);
#endif
        if (lane == kk) score[h] = valid_key ? dot[h] * scale : -INFINITY;
      }
#endif
    }
#if defined(LIE_QWEN_ATTENTION_GROUP_SCATTER_SCORE)
    // Exchange one bit of the register number with the corresponding
    // bit of the lane octet. Restore score[head] for key lane.
    const auto swap_slot = [&]<int Offset>(float& low, float& high) {
      const bool upper = (lane & Offset) != 0;
      const float sent = upper ? low : high;
      const float other = lie::qwen_hip::vector::native_q8::xor_lane<Offset>(sent);
      low = upper ? other : low;
      high = upper ? high : other;
    };
    swap_slot.template operator()<8>(score[0], score[1]);
    swap_slot.template operator()<8>(score[2], score[3]);
    swap_slot.template operator()<16>(score[0], score[2]);
    swap_slot.template operator()<16>(score[1], score[3]);
#endif
#if defined(LIE_QWEN_ATTENTION_GROUP_SIX)
    float tile_max[kGroup] = {score[0], score[1], score[2], score[3], score[4], score[5]};
#elif defined(LIE_QWEN_ATTENTION_GROUP_FOUR)
    float tile_max[kGroup] = {score[0], score[1], score[2], score[3]};
#else
    float tile_max[kGroup] = {score[0], score[1], score[2]};
#endif
#if defined(LIE_QWEN_ATTENTION_GROUP_HEAD_FINALIZE)
#if defined(LIE_QWEN_ATTENTION_GROUP_DPP_SOFTMAX)
    constexpr bool kDppSoftmax = true;
#else
    constexpr bool kDppSoftmax = false;
#endif
    ReduceHeadLane<true, kDppSoftmax>(tile_max, shared, lane, wave);
#else
    Reduce<true>(tile_max, shared, lane, wave);
#endif
#if defined(LIE_QWEN_ATTENTION_GROUP_READLANE)
    float own_probability[kGroup];
#endif
    float tile_sum[kGroup];
    float rescale[kGroup];
#pragma unroll
    for (std::uint32_t h = 0; h < kGroup; ++h) {
      const float next = fmaxf(max[h], tile_max[h]);
      rescale[h] = max[h] == -INFINITY ? 0.0f : __expf(max[h] - next);
#if defined(LIE_QWEN_ATTENTION_GROUP_READLANE)
      own_probability[h] = score[h] == -INFINITY ? 0.0f : __expf(score[h] - next);
      tile_sum[h] = own_probability[h];
#else
      weights[h][i] = score[h] == -INFINITY ? 0.0f : __expf(score[h] - next);
      tile_sum[h] = weights[h][i];
#endif
      max[h] = next;
    }
#if defined(LIE_QWEN_ATTENTION_GROUP_HEAD_FINALIZE)
    // Each wave can publish the sum while peers still read the maximum.
    ReduceHeadLane<false, kDppSoftmax>(tile_sum, sum_shared, lane, wave);
#else
    Reduce<false>(tile_sum, shared, lane, wave);
#endif
#pragma unroll
    for (std::uint32_t h = 0; h < kGroup; ++h) {
      sum[h] = sum[h] * rescale[h] + tile_sum[h];
#pragma unroll
      for (std::uint32_t d = 0; d < kLaneValues; ++d) {
        acc[h][d] *= rescale[h];
      }
    }
#if !defined(LIE_QWEN_ATTENTION_GROUP_READLANE)
    __syncthreads();
#endif
    for (std::uint32_t kk = 0; kk < kWave; ++kk) {
#ifndef LIE_QWEN_ATTENTION_GROUP_WAVE_KEYS
      const auto slot = wave * kWave + kk;
#endif
#if defined(LIE_QWEN_ATTENTION_GROUP_READLANE)
      float w[kGroup];
      bool visible = false;
#pragma unroll
      for (std::uint32_t h = 0; h < kGroup; ++h) {
        // The source lane is uniform. Keep the broadcast on the scalar path.
        w[h] = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(own_probability[h]), kk));
        visible |= w[h] != 0.0f;
      }
      if (visible) {
#elif defined(LIE_QWEN_ATTENTION_GROUP_SIX)
      const float w[kGroup] = {weights[0][slot], weights[1][slot], weights[2][slot], weights[3][slot], weights[4][slot], weights[5][slot]};
      if (w[0] != 0.0f || w[1] != 0.0f || w[2] != 0.0f || w[3] != 0.0f || w[4] != 0.0f || w[5] != 0.0f) {
#elif defined(LIE_QWEN_ATTENTION_GROUP_FOUR)
      const float w[kGroup] = {weights[0][slot], weights[1][slot], weights[2][slot], weights[3][slot]};
      if (w[0] != 0.0f || w[1] != 0.0f || w[2] != 0.0f || w[3] != 0.0f) {
#else
      const float w[kGroup] = {weights[0][slot], weights[1][slot], weights[2][slot]};
      if (w[0] != 0.0f || w[1] != 0.0f || w[2] != 0.0f) {
#endif
        float packet[kLaneValues];
#ifdef LIE_QWEN_ATTENTION_GROUP_WAVE_KEYS
        LoadValues(v_head + std::size_t{key_at(kk)} * kKvStride, lane, packet);
#elif defined(LIE_QWEN_ATTENTION_GROUP_DENSE_IMPLICIT)
        LoadValues(v_head + std::size_t{dense_key(kk)} * kKvStride, lane, packet);
#else
        LoadValues(v_head + std::size_t{keys[slot]} * kKvStride, lane, packet);
#endif
#pragma unroll
        for (std::uint32_t h = 0; h < kGroup; ++h) {
          if (w[h] != 0.0f) {
#pragma unroll
            for (std::uint32_t d = 0; d < kLaneValues; ++d) {
              acc[h][d] += w[h] * packet[d];
            }
          }
        }
      }
    }
#ifdef LIE_QWEN_ATTENTION_GROUP_WAVE_KEYS
    // The next max barrier precedes reuse of sum_shared. The current sum
    // barrier already retired reads of shared. A compact tile owns no LDS
    // keys, so only the native bitmap/tail path needs the retirement barrier.
    if constexpr (!WaveKeys) __syncthreads();
  };
  const auto tile_step = [&]() __attribute__((always_inline)) {
    step.template operator()<false>(0);
#elif defined(LIE_QWEN_ATTENTION_GROUP_DENSE_IMPLICIT) && \
      defined(LIE_QWEN_ATTENTION_GROUP_READLANE) && defined(LIE_QWEN_ATTENTION_GROUP_HEAD_FINALIZE)
    // The following max barrier retires all prior sum readers before reuse.
#else
    __syncthreads();
#endif
  };

#if defined(LIE_QWEN_ATTENTION_GROUP_DENSE_IMPLICIT)
  // Visit the same ordered dense keys and tail sentinel without publishing
  // a shared index array before each tile.
#if defined(LIE_QWEN_ATTENTION_GROUP_FULL_TILES)
  const std::uint32_t full_end = n_kv / kTile * kTile;
  for (std::uint32_t tile = 0; tile < full_end; tile += kTile)
    tile_step.template operator()<true>(tile);
  if (full_end < n_kv)
    tile_step.template operator()<false>(full_end);
#else
  for (std::uint32_t tile = 0; tile < n_kv; tile += kTile) {
    tile_step(tile);
  }
#endif
#else
  constexpr std::uint32_t split = 0;
  constexpr std::uint32_t splits = 1;
  constexpr std::uint32_t ratio = 4;
  const std::uint32_t tail_start = (n_kv / ratio) * ratio;
#if defined(LIE_QWEN_ATTENTION_GROUP_COMPACT)
  if (words && compact_counts[row] <= compact_capacity) {
    // At ratio 4 the native traversal carries every incomplete 64-block
    // tile until the next window. A sorted list therefore has the same
    // complete tiles, partial final tile and separate causal tail.
    constexpr std::uint32_t per_tile = kTile / ratio;
    const auto* blocks = compact_blocks + std::size_t{row} * compact_capacity;
    const std::uint32_t count = compact_counts[row];
    for (std::uint32_t tile = 0; tile < count; tile += per_tile) {
      const std::uint32_t entry = tile + i / ratio;
#ifdef LIE_QWEN_ATTENTION_GROUP_WAVE_KEYS
      const auto key = entry < count ? blocks[entry] * ratio + i % ratio : n_kv;
      step.template operator()<true>(key);
#else
      keys[i] = entry < count ? blocks[entry] * ratio + i % ratio : n_kv;
      __syncthreads();
      tile_step();
#endif
    }
    if (tail_start < n_kv) {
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
#endif
#pragma unroll
  for (std::uint32_t h = 0; h < kGroup; ++h) {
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
    out[q_base + h * kDim + i] = result / sum[h];
  }
