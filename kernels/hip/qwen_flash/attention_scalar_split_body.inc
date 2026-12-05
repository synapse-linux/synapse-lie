// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Shared scalar split arithmetic. The compact path preserves each split's tile order.
  constexpr std::uint32_t kTile = 256;
  constexpr std::uint32_t kWindow = 1024;  // blocks compacted per pass
  const std::uint32_t split = blockIdx.z;
  const std::uint32_t splits = gridDim.z;
  __shared__ float qs[256];
  __shared__ float p[kTile];
  __shared__ float shared[32];
  __shared__ std::uint32_t keys[kTile];
  // Room for one carried partial tile at the model's ratio of 4 (under a
  // tile's worth of blocks). A whole tile of keys would push the kernel past
  // 16 KiB of LDS and cost a resident block per CU on multi-row calls; below
  // ratio 4 a partial tile too big to carry is attended in its window.
  constexpr std::uint32_t kCarry = kTile / 4;
  __shared__ std::uint32_t list[kWindow + kCarry];
  __shared__ std::uint32_t wave_total[8];
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t pos = *start_pos + t;
  const std::uint32_t kvh = h / (heads / kv_heads);
  const std::uint32_t n_kv = pos + 1;
  const std::uint32_t tail_start = (n_kv / ratio) * ratio;
  const std::uint32_t* words =
      mask == nullptr ? nullptr
                      : mask + static_cast<std::size_t>(t) * mask_words;
  const float scale = rsqrtf(static_cast<float>(d));
  const std::uint32_t i = threadIdx.x;
  const std::uint32_t lane = i & 31u;
  const std::uint32_t wave = i >> 5u;
  qs[i] = i < d ? q[(static_cast<std::size_t>(t) * heads + h) * d + i] : 0.0f;
  __syncthreads();
  float m = -INFINITY;
  float l = 0.0f;
  // Every wave accumulates its own 32 keys of each tile into a partial
  // context row (eight dims per lane); the partials are summed at the end.
  float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  const std::size_t kv_stride = static_cast<std::size_t>(kv_heads) * d;
  const __half* k_head = k_cache + kvh * d;
  const __half* v_head = v_cache + kvh * d;

  // Loads eight contiguous halves as floats: one 16-byte load per lane, so a
  // wave reads a whole 256-wide row at once.
  const auto load8 = [&](const __half* row, float* out8) {
    const uint4 packed = *reinterpret_cast<const uint4*>(row + (lane * 8));
    const auto* h2 = reinterpret_cast<const __half2*>(&packed);
#pragma unroll
    for (std::uint32_t j = 0; j < 4; ++j) {
      const float2 f = __half22float2(h2[j]);
      out8[2 * j] = f.x;
      out8[2 * j + 1] = f.y;
    }
  };

  // One tile: lane i holds key position keys[i] (n_kv marks an empty lane).
  // Scores: wave w takes keys 32w..32w+31, a wave-wide dot product per key.
  // Values: the same split, eight dims per lane.
  const auto tile_step = [&]() {
    float qv[8];
#pragma unroll
    for (std::uint32_t j = 0; j < 8; ++j) {
      qv[j] = qs[(lane * 8) + j];
    }
    float s_mine = -INFINITY;
    for (std::uint32_t kk = 0; kk < 32; ++kk) {
      const std::uint32_t slot = (wave * 32) + kk;
      const std::uint32_t j = keys[slot];
      float dot = 0.0f;
      if (j < n_kv) {
        float kv[8];
        load8(k_head + (static_cast<std::size_t>(j) * kv_stride), kv);
#pragma unroll
        for (std::uint32_t x = 0; x < 8; ++x) {
          dot += qv[x] * kv[x];
        }
      }
      dot = WaveSum(dot);
      if (lane == kk) {
        s_mine = j < n_kv ? dot * scale : -INFINITY;
      }
    }
    const float tile_max = BlockMax(s_mine, shared);
    const float m_new = fmaxf(m, tile_max);
    const float rescale = m == -INFINITY ? 0.0f : __expf(m - m_new);
    const float pj = s_mine == -INFINITY ? 0.0f : __expf(s_mine - m_new);
    p[i] = pj;
    const float tile_sum = BlockSum(pj, shared);
    l = l * rescale + tile_sum;
#pragma unroll
    for (std::uint32_t x = 0; x < 8; ++x) {
      acc[x] *= rescale;
    }
    m = m_new;
    __syncthreads();
    for (std::uint32_t kk = 0; kk < 32; ++kk) {
      const std::uint32_t slot = (wave * 32) + kk;
      const float w = p[slot];
      if (w != 0.0f) {
        float vv[8];
        load8(v_head + (static_cast<std::size_t>(keys[slot]) * kv_stride), vv);
#pragma unroll
        for (std::uint32_t x = 0; x < 8; ++x) {
          acc[x] += w * vv[x];
        }
      }
    }
    __syncthreads();
  };

#if defined(LIE_QWEN_ATTENTION_COMPACT_SPLITS_BODY)
  if (words && ratio == 4 && compact_counts[t] <= compact_capacity) {
    constexpr std::uint32_t per_tile = kTile / 4;
    const auto count = compact_counts[t];
    const auto* blocks = compact_blocks + static_cast<std::size_t>(t) * compact_capacity;
    for (std::uint32_t tile = split * per_tile; tile < count; tile += splits * per_tile) {
      const auto entry = tile + i / 4;
      keys[i] = entry < count ? blocks[entry] * 4 + i % 4 : n_kv;
      __syncthreads();
      tile_step();
    }
    if (tail_start < n_kv && split == 0) {
      keys[i] = tail_start + i < n_kv ? tail_start + i : n_kv;
      __syncthreads();
      tile_step();
    }
  } else {
#endif
#include "attention_scalar_tiles.inc"
#if defined(LIE_QWEN_ATTENTION_COMPACT_SPLITS_BODY)
  }
#endif
  // Sum the eight wave partials: wave w's lane holds dims 8*lane..+7.
  __shared__ float red[8][256];
#pragma unroll
  for (std::uint32_t x = 0; x < 8; ++x) {
    red[wave][(lane * 8) + x] = acc[x];
  }
  __syncthreads();
  float total = 0.0f;
  for (std::uint32_t w = 0; w < 8; ++w) {
    total += red[w][i];
  }
  if (splits == 1) {
    if (i < d) {
      out[(static_cast<std::size_t>(t) * heads + h) * d + i] = total / l;
    }
    return;
  }
  float* part =
      partials +
      ((static_cast<std::size_t>(t) * heads + h) * splits + split) * (d + 2);
  if (i < d) {
    part[2 + i] = total;
  }
  if (i == 0) {
    part[0] = m;
    part[1] = l;
  }
