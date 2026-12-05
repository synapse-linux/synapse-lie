// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#ifndef LIE_QWEN_HIP_ATTENTION_HPP
#define LIE_QWEN_HIP_ATTENTION_HPP
#include "scalar.hpp"
#include "reductions.hpp"
#include "f16_math.hpp"
#include "rope.hpp"
#include <algorithm>
#include <cmath>
namespace lie::qwen_hip::attention {
using scalar::kThreads;using scalar::WaveSum;using scalar::SigmoidF;
using reductions::BlockSum;using reductions::BlockMax;
using namespace f16_math;
/// grid (heads, queries), block 256 = head dim. Keys stream in tiles of 256
/// positions: lane j scores key j of the tile, then lane d accumulates
/// value column d with online softmax rescaling. In the sparse window the
/// tiles are gathered from the query's selected blocks (compacted through
/// LDS in windows of 1024 blocks, tiles cut across windows), so the key
/// work costs the budget rather than the context.
/// grid.z splits the key tiles round-robin across `gridDim.z` blocks; with
/// more than one split each block writes (max, sum, unnormalized acc) to
/// `partials[(t * heads + h) * splits + z]` and AttentionMergeKernel
/// combines them, otherwise the normalized row goes straight to `out`.
__global__ void AttentionKernel(const float* q, const __half* k_cache,
                                const __half* v_cache,
                                const std::uint32_t* mask,
                                std::uint32_t mask_words, float* out,
                                float* partials, const std::uint32_t* start_pos,
                                std::uint32_t heads, std::uint32_t kv_heads,
                                std::uint32_t d, std::uint32_t ratio) {
#include "attention_scalar_split_body.inc"
}
#if defined(LIE_QWEN_F32_HEAD_PAIR_ENABLED) && LIE_QWEN_F32_HEAD_PAIR_ENABLED
__global__ void AttentionScalarCompactSplits(const float* q, const __half* k_cache,
                                const __half* v_cache, const std::uint32_t* mask,
                                std::uint32_t mask_words, float* out, float* partials,
                                const std::uint32_t* start_pos, std::uint32_t heads,
                                std::uint32_t kv_heads, std::uint32_t d, std::uint32_t ratio,
                                const std::uint32_t* compact_blocks,
                                const std::uint32_t* compact_counts,
                                std::uint32_t compact_capacity) {
#define LIE_QWEN_ATTENTION_COMPACT_SPLITS_BODY
#include "attention_scalar_split_body.inc"
#undef LIE_QWEN_ATTENTION_COMPACT_SPLITS_BODY
}
#endif


/// grid (heads, queries): merges the split partials of one row with the
/// usual log-sum-exp rescaling.
__global__ void AttentionMergeKernel(const float* partials, float* out,
                                     std::uint32_t heads, std::uint32_t d,
                                     std::uint32_t splits) {
  const std::uint32_t h = blockIdx.x;
  const std::uint32_t t = blockIdx.y;
  const std::uint32_t i = threadIdx.x;
  const float* base =
      partials + (static_cast<std::size_t>(t) * heads + h) * splits * (d + 2);
  float m = -INFINITY;
  for (std::uint32_t s = 0; s < splits; ++s) {
    m = fmaxf(m, base[s * (d + 2)]);
  }
  float l = 0.0f;
  float acc = 0.0f;
  for (std::uint32_t s = 0; s < splits; ++s) {
    const float* part = base + s * (d + 2);
    const float ms = part[0];
    const float scale = ms == -INFINITY ? 0.0f : __expf(ms - m);
    l += part[1] * scale;
    if (i < d) {
      acc += part[2 + i] * scale;
    }
  }
  if (i < d) {
    out[(static_cast<std::size_t>(t) * heads + h) * d + i] = acc / l;
  }
}

}
#include "attention_wmma.hpp"
#endif
