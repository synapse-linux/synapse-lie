// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#include "lie/hip_qwen_attention.h"
#include "lie/qwen_attention_model.h"
#include "attention.hpp"
#if defined(LIE_QWEN_F32_HEAD_PAIR_ENABLED) && LIE_QWEN_F32_HEAD_PAIR_ENABLED
#include "attention_scalar_head_pair.hpp"
#include "attention_scalar_head_triple.hpp"
#include "lie/kernel_plan.h"
#include <cstdlib>
#include "attention_merge_pack_q8.hpp"
#endif
using namespace lie::qwen_hip::attention;

namespace {
void EnqueueScalarAttention(const lie_qwen_attention_plan& plan, const float* query,
    const void* keys, const void* values, const uint32_t* mask, uint32_t mask_words,
    float* output, float* partials, const uint32_t* position, uint32_t heads,
    uint32_t kv_heads, uint32_t head_dim, uint32_t ratio, hipStream_t stream) {
  const auto& grid = plan.launch;
  hipLaunchKernelGGL(AttentionKernel, dim3(grid.x, grid.y, grid.z), dim3(grid.threads),
      0, stream, query, static_cast<const __half*>(keys), static_cast<const __half*>(values),
      mask, mask_words, output, partials, position, heads, kv_heads, head_dim, ratio);
}
}

extern "C" bool lie_hip_qwen_attention_scalar(const float* q, const void* k_cache_buffer, const void* v_cache_buffer,
               const uint32_t* mask, uint32_t mask_words, float* out,
               float* partials, uint32_t splits, uint32_t n_tokens,
               const uint32_t* start_pos, uint32_t heads,
               uint32_t kv_heads, uint32_t d, uint32_t ratio,
               void* stream_handle) {
  const auto stream=static_cast<hipStream_t>(stream_handle);

  lie_qwen_attention_plan plan{};
  if(!q||!k_cache_buffer||!v_cache_buffer||!out||!start_pos||(mask&&!mask_words)||
     !lie_qwen_attention_scalar_plan(n_tokens,heads,kv_heads,d,ratio,splits,partials!=nullptr,&plan))return false;
  const uint32_t z=plan.launch.z;
  EnqueueScalarAttention(plan, q, k_cache_buffer, v_cache_buffer, mask, mask_words, out,
                         partials, start_pos, heads, kv_heads, d, ratio, stream);
  if (plan.merge.x) {
    hipLaunchKernelGGL(AttentionMergeKernel, dim3(plan.merge.x,plan.merge.y,plan.merge.z),
                       dim3(plan.merge.threads), 0, stream, partials, out, heads, d, z);
  }

  return true;
}

#if defined(LIE_QWEN_F32_HEAD_PAIR_ENABLED) && LIE_QWEN_F32_HEAD_PAIR_ENABLED
namespace {
bool SingletonSplitGeometry(const lie_qwen_attention_plan& plan, uint32_t workgroups = 24) {
  const auto& grid = plan.launch;
  const auto& merge = plan.merge;
  return grid.x == workgroups && grid.y == 1 && grid.z == 8 && grid.threads == 256 &&
         merge.x == 24 && merge.y == 1 && merge.z == 1 && merge.threads == 256;
}

bool EnqueueCompactPartials(
    const lie_qwen_attention_compact_decode_plan* plan, const float* query, const void* keys,
    const void* values, const uint32_t* mask, float* output, float* partials,
    const uint32_t* position, void* workspace, size_t workspace_bytes, hipStream_t stream) {
  constexpr std::uint32_t capacity = LIE_QWEN_ATTENTION_COMPACT_BLOCKS;
  constexpr std::size_t required = (capacity + 1u) * sizeof(uint32_t);
  if (!plan || !query || !keys || !values || !mask || !partials || !position ||
      !workspace || reinterpret_cast<std::uintptr_t>(workspace) % alignof(uint32_t) ||
      workspace_bytes < required || plan->workspace_bytes != required || !plan->mask_words ||
      !plan->scalar.sparse || !SingletonSplitGeometry(plan->scalar, plan->paired_heads ? 12 : 24))
    return false;
  const auto& scalar = plan->scalar;
  auto* blocks = static_cast<uint32_t*>(workspace);
  auto* count = blocks + capacity;
  // Both list producers finish before the split consumers on this stream.
  if (!plan->ordered_from_indexer)
    hipLaunchKernelGGL(CompactHeadPairMaskRows, dim3(1), dim3(256), 0, stream,
        mask, plan->mask_words, position, blocks, count, capacity);
  const dim3 grid(scalar.launch.x, scalar.launch.y, scalar.launch.z);
  const dim3 block(scalar.launch.threads);
  if (plan->paired_heads) {
    hipLaunchKernelGGL(AttentionScalarCompactPairedSplits, grid, block, 0, stream,
        query, static_cast<const __half*>(keys), static_cast<const __half*>(values), mask,
        plan->mask_words, partials, position, blocks, count, capacity);
  } else {
    hipLaunchKernelGGL(AttentionScalarCompactSplits, grid, block, 0, stream,
        query, static_cast<const __half*>(keys), static_cast<const __half*>(values), mask,
        plan->mask_words, output, partials, position, 24, 2, 256, 4, blocks, count, capacity);
  }
  return true;
}
}
#endif

extern "C" bool lie_hip_qwen_attention_compact_decode(
    const lie_qwen_attention_compact_decode_plan* plan, const float* query, const void* keys,
    const void* values, const uint32_t* mask, float* output, float* partials,
    const uint32_t* position, void* workspace, size_t workspace_bytes, void* stream_handle) {
#if defined(LIE_QWEN_F32_HEAD_PAIR_ENABLED) && LIE_QWEN_F32_HEAD_PAIR_ENABLED
  const auto stream = static_cast<hipStream_t>(stream_handle);
  if (!output || !EnqueueCompactPartials(plan, query, keys, values, mask, output, partials,
                                        position, workspace, workspace_bytes, stream))
    return false;
  hipLaunchKernelGGL(AttentionMergeKernel, dim3(plan->scalar.merge.x),
      dim3(plan->scalar.merge.threads), 0, stream, partials, output, 24, 256, 8);
  return true;
#else
  (void)plan; (void)query; (void)keys; (void)values; (void)mask; (void)output;
  (void)partials; (void)position; (void)workspace; (void)workspace_bytes; (void)stream_handle;
  return false;
#endif
}

extern "C" bool lie_hip_qwen_attention_q8_merge(
    const lie_qwen_attention_plan* plan, const lie_qwen_attention_compact_decode_plan* compact,
    const float* query, const void* keys, const void* values, const uint32_t* mask,
    uint32_t mask_words, const float* gate, void* packed_output, float* partials,
    const uint32_t* position, void* workspace, size_t workspace_bytes, void* stream_handle) {
#if defined(LIE_QWEN_F32_HEAD_PAIR_ENABLED) && LIE_QWEN_F32_HEAD_PAIR_ENABLED
  if (!plan || !SingletonSplitGeometry(*plan) || !query || !keys || !values || !gate ||
      !packed_output || !partials || !position || (mask && !mask_words) ||
      reinterpret_cast<std::uintptr_t>(packed_output) % alignof(block_q8_1))
    return false;
  const auto stream = static_cast<hipStream_t>(stream_handle);
  if (compact) {
    if (compact->mask_words != mask_words || !EnqueueCompactPartials(compact, query,
          keys, values, mask, nullptr, partials, position, workspace, workspace_bytes, stream))
      return false;
  } else {
    EnqueueScalarAttention(*plan, query, keys, values, mask, mask_words, nullptr,
                           partials, position, 24, 2, 256, 4, stream);
  }
  hipLaunchKernelGGL(AttentionMergeSigmoidPack, dim3(plan->merge.x),
      dim3(plan->merge.threads), 0, stream, partials, gate,
      static_cast<block_q8_1*>(packed_output), 8);
  return true;
#else
  (void)plan; (void)compact; (void)query; (void)keys; (void)values; (void)mask;
  (void)mask_words; (void)gate; (void)packed_output; (void)partials; (void)position;
  (void)workspace; (void)workspace_bytes; (void)stream_handle;
  return false;
#endif
}

#if defined(LIE_QWEN_F32_HEAD_PAIR_ENABLED) && LIE_QWEN_F32_HEAD_PAIR_ENABLED
extern "C" bool lie_hip_qwen_attention_head_pair(const lie_qwen_attention_plan* plan,
               const float* q, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* out,
               const uint32_t* start_pos, void* stream) {
  if (!plan || !q || !keys || !values || !out || !start_pos ||
      plan->sparse != (mask != nullptr) || (mask && !mask_words) ||
      plan->heads_per_block != 2 || plan->launch.x != 12 || plan->launch.y != 2048 ||
      plan->launch.z != 1 || plan->launch.threads != 256)
    return false;
  hipLaunchKernelGGL(AttentionScalarHeadPair, dim3(plan->launch.x, plan->launch.y),
      dim3(plan->launch.threads), 0, static_cast<hipStream_t>(stream),
      q, static_cast<const __half*>(keys), static_cast<const __half*>(values),
      mask, mask_words, out, start_pos);
  return true;
}
static bool EnqueueHeadTriple(const lie_qwen_attention_plan* plan,
               const float* q, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* out,
               const uint32_t* start_pos, void* stream, bool qualified_bitmap_dpp) {
  if (!plan || !q || !keys || !values || !out || !start_pos ||
      plan->sparse != (mask != nullptr) || (mask && !mask_words) ||
      plan->heads_per_block != 3 || plan->launch.x != 8 || plan->launch.y != 2048 ||
      plan->launch.z != 1 || plan->launch.threads != 256)
    return false;
  const dim3 grid(plan->launch.x, plan->launch.y);
  const dim3 threads(plan->launch.threads);
  const auto handle = static_cast<hipStream_t>(stream);
  const auto* key_data = static_cast<const __half*>(keys);
  const auto* value_data = static_cast<const __half*>(values);
#if defined(LIE_QWEN_ATTENTION_ORDERED_DENSE_GFX1151) && LIE_QWEN_ATTENTION_ORDERED_DENSE_GFX1151
  if (mask) {
    static const char* override_bitmap_dpp = std::getenv("LIE_DIAG_F32_BITMAP_DPP");
    if (lie_kernel_variant_enabled(qualified_bitmap_dpp, override_bitmap_dpp)) {
      hipLaunchKernelGGL(AttentionScalarHeadTripleBitmapDpp, grid, threads, 0, handle,
          q, key_data, value_data, mask, mask_words, out, start_pos);
      return true;
    }
  }
#else
  (void)qualified_bitmap_dpp;
#endif
  hipLaunchKernelGGL(AttentionScalarHeadTriple, grid, threads, 0, handle,
      q, key_data, value_data, mask, mask_words, out, start_pos);
  return true;
}

extern "C" bool lie_hip_qwen_attention_head_triple(const lie_qwen_attention_plan* plan,
               const float* q, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* out,
               const uint32_t* start_pos, void* stream) {
  return EnqueueHeadTriple(plan, q, keys, values, mask, mask_words, out, start_pos, stream, false);
}

extern "C" bool lie_hip_qwen_attention_head_triple_bitmap_dpp(const lie_qwen_attention_plan* plan,
               const float* q, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* out,
               const uint32_t* start_pos, void* stream) {
  return EnqueueHeadTriple(plan, q, keys, values, mask, mask_words, out, start_pos, stream, true);
}

enum class DenseHeadGroup { finalized, full_tiles, dpp, quad_dpp, quad_score_prefetch, quad_softmax_dpp,
                            quad_scatter_ar, quad_scatter_prefetch };

static bool EnqueueDenseHeadGroup(const lie_qwen_attention_plan* plan,
               const float* q, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* out,
               const uint32_t* start_pos, void* stream, DenseHeadGroup variant) {
  const bool quad = variant == DenseHeadGroup::quad_dpp ||
                    variant == DenseHeadGroup::quad_score_prefetch ||
                    variant == DenseHeadGroup::quad_softmax_dpp ||
                    variant == DenseHeadGroup::quad_scatter_ar ||
                    variant == DenseHeadGroup::quad_scatter_prefetch;
#if defined(LIE_QWEN_ATTENTION_ORDERED_DENSE_GFX1151) && LIE_QWEN_ATTENTION_ORDERED_DENSE_GFX1151
  if (mask)
    return false;
  const uint32_t heads = quad ? 4u : 3u;
  if (!plan || !q || !keys || !values || !out || !start_pos ||
      plan->sparse ||
      plan->heads_per_block != heads || plan->launch.x != 24u / heads || plan->launch.y != 2048 ||
      plan->launch.z != 1 || plan->launch.threads != 256)
    return false;
  const dim3 grid(plan->launch.x, plan->launch.y);
  const dim3 threads(plan->launch.threads);
  const auto handle = static_cast<hipStream_t>(stream);
  const auto* key_data = static_cast<const __half*>(keys);
  const auto* value_data = static_cast<const __half*>(values);
  if (variant == DenseHeadGroup::quad_scatter_ar)
    hipLaunchKernelGGL(AttentionScalarHeadQuadScatterAr, grid, threads, 0, handle,
        q, key_data, value_data, out, start_pos);
  else if (variant == DenseHeadGroup::quad_scatter_prefetch)
    hipLaunchKernelGGL(AttentionScalarHeadQuadScatter, grid, threads, 0, handle,
        q, key_data, value_data, out, start_pos);
  else if (variant == DenseHeadGroup::quad_softmax_dpp)
    hipLaunchKernelGGL(AttentionScalarHeadQuadSoftmaxDpp, grid, threads, 0, handle,
        q, key_data, value_data, out, start_pos);
  else if (variant == DenseHeadGroup::quad_score_prefetch)
    hipLaunchKernelGGL(AttentionScalarHeadQuadScorePrefetch, grid, threads, 0, handle,
        q, key_data, value_data, out, start_pos);
  else if (variant == DenseHeadGroup::quad_dpp)
    hipLaunchKernelGGL(AttentionScalarHeadQuadDenseDpp, grid, threads, 0, handle,
        q, key_data, value_data, out, start_pos);
  else if (variant == DenseHeadGroup::dpp)
    hipLaunchKernelGGL(AttentionScalarHeadTripleDenseDpp, grid, threads, 0, handle,
        q, key_data, value_data, out, start_pos);
  else if (variant == DenseHeadGroup::full_tiles)
    hipLaunchKernelGGL(AttentionScalarHeadTripleDenseFullTiles, grid, threads, 0, handle,
        q, key_data, value_data, out, start_pos);
  else
    hipLaunchKernelGGL(AttentionScalarHeadTripleDenseFinalized, grid, threads, 0, handle,
        q, key_data, value_data, out, start_pos);
  (void)mask_words;
  return true;
#else
  if (quad)
    return false;
  return lie_hip_qwen_attention_head_triple(plan, q, keys, values, mask,
                                            mask_words, out, start_pos, stream);
#endif
}

extern "C" bool lie_hip_qwen_attention_head_triple_dense_finalized(const lie_qwen_attention_plan* plan,
               const float* q, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* out,
               const uint32_t* start_pos, void* stream) {
  return EnqueueDenseHeadGroup(plan, q, keys, values, mask, mask_words, out, start_pos, stream,
                               DenseHeadGroup::finalized);
}

extern "C" bool lie_hip_qwen_attention_head_triple_dense_full_tiles(const lie_qwen_attention_plan* plan,
               const float* q, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* out,
               const uint32_t* start_pos, void* stream) {
  return EnqueueDenseHeadGroup(plan, q, keys, values, mask, mask_words, out, start_pos, stream,
                               DenseHeadGroup::full_tiles);
}

extern "C" bool lie_hip_qwen_attention_head_triple_dense_dpp(const lie_qwen_attention_plan* plan,
               const float* q, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* out,
               const uint32_t* start_pos, void* stream) {
  return EnqueueDenseHeadGroup(plan, q, keys, values, mask, mask_words, out, start_pos, stream,
                               DenseHeadGroup::dpp);
}

extern "C" bool lie_hip_qwen_attention_head_quad_dense_dpp(const lie_qwen_attention_plan* plan,
               const float* q, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* out,
               const uint32_t* start_pos, void* stream) {
  return EnqueueDenseHeadGroup(plan, q, keys, values, mask, mask_words, out, start_pos, stream,
                               DenseHeadGroup::quad_dpp);
}

extern "C" bool lie_hip_qwen_attention_head_quad_score_prefetch(const lie_qwen_attention_plan* plan,
               const float* q, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* out,
               const uint32_t* start_pos, void* stream) {
  return EnqueueDenseHeadGroup(plan, q, keys, values, mask, mask_words, out, start_pos, stream,
                               DenseHeadGroup::quad_score_prefetch);
}

extern "C" bool lie_hip_qwen_attention_head_quad_softmax_dpp(const lie_qwen_attention_plan* plan,
               const float* q, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* out,
               const uint32_t* start_pos, void* stream) {
  return EnqueueDenseHeadGroup(plan, q, keys, values, mask, mask_words, out, start_pos, stream,
                               DenseHeadGroup::quad_softmax_dpp);
}

extern "C" bool lie_hip_qwen_attention_head_quad_scatter_ar(const lie_qwen_attention_plan* plan,
               const float* q, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* out,
               const uint32_t* start_pos, void* stream) {
  return EnqueueDenseHeadGroup(plan, q, keys, values, mask, mask_words, out, start_pos, stream,
                               DenseHeadGroup::quad_scatter_ar);
}

extern "C" bool lie_hip_qwen_attention_head_quad_scatter_prefetch(const lie_qwen_attention_plan* plan,
               const float* q, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* out,
               const uint32_t* start_pos, void* stream) {
  return EnqueueDenseHeadGroup(plan, q, keys, values, mask, mask_words, out, start_pos, stream,
                               DenseHeadGroup::quad_scatter_prefetch);
}

enum class HeadGroupSoftmax { shared, readlane, finalize };

template<std::uint32_t group, HeadGroupSoftmax softmax = HeadGroupSoftmax::shared,
         bool qualified_wave_keys = false>
static bool HeadGroupCompact(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* workspace, size_t workspace_bytes, void* handle) {
  constexpr std::size_t rows = 2048;
  static_assert(group == 2 || group == 3 || group == 4 || group == 6);
  static_assert(softmax == HeadGroupSoftmax::shared || group == 4 ||
                (group == 6 && softmax == HeadGroupSoftmax::finalize));
  static_assert(!qualified_wave_keys || (group == 6 && softmax == HeadGroupSoftmax::finalize));
  constexpr std::uint32_t groups = 24 / group;
  constexpr std::size_t slots = rows * LIE_QWEN_ATTENTION_COMPACT_BLOCKS;
  if (!plan || !query || !keys || !values || !mask || !mask_words || !output || !position ||
      !workspace || reinterpret_cast<std::uintptr_t>(workspace) % alignof(uint32_t) ||
      workspace_bytes < (slots + rows) * sizeof(uint32_t) ||
      !plan->sparse || plan->heads_per_block != group || plan->launch.x != groups ||
      plan->launch.y != rows || plan->launch.z != 1 || plan->launch.threads != 256)
    return false;
  auto* blocks = static_cast<uint32_t*>(workspace);
  auto* counts = blocks + slots;
  const auto stream = static_cast<hipStream_t>(handle);
  hipLaunchKernelGGL(CompactHeadPairMaskRows, dim3(rows), dim3(plan->launch.threads), 0, stream,
      mask, mask_words, position, blocks, counts, LIE_QWEN_ATTENTION_COMPACT_BLOCKS);
  if constexpr (group == 6 && softmax == HeadGroupSoftmax::finalize) {
    static const bool wave_keys =
        lie_kernel_variant_enabled(qualified_wave_keys, std::getenv("LIE_DIAG_F32_COMPACT_WAVE_KEYS"));
    if (wave_keys) {
      hipLaunchKernelGGL(AttentionScalarHeadSixReadLaneHeadFinalizeWaveKeys, dim3(plan->launch.x, rows),
          dim3(plan->launch.threads), 0, stream, query, static_cast<const __half*>(keys),
          static_cast<const __half*>(values), mask, mask_words, output, position, blocks, counts,
          LIE_QWEN_ATTENTION_COMPACT_BLOCKS);
    } else {
      hipLaunchKernelGGL(AttentionScalarHeadSixReadLaneHeadFinalize, dim3(plan->launch.x, rows),
          dim3(plan->launch.threads), 0, stream, query, static_cast<const __half*>(keys),
          static_cast<const __half*>(values), mask, mask_words, output, position, blocks, counts,
          LIE_QWEN_ATTENTION_COMPACT_BLOCKS);
    }
  } else if constexpr (group == 6) {
    hipLaunchKernelGGL(AttentionScalarHeadSixCompact, dim3(plan->launch.x, rows), dim3(plan->launch.threads),
        0, stream, query, static_cast<const __half*>(keys), static_cast<const __half*>(values),
        mask, mask_words, output, position, blocks, counts, LIE_QWEN_ATTENTION_COMPACT_BLOCKS);
  } else if constexpr (softmax == HeadGroupSoftmax::finalize) {
    static const bool wave_keys = lie_kernel_variant_enabled(false, std::getenv("LIE_DIAG_F32_COMPACT_WAVE_KEYS"));
    if (wave_keys) {
      hipLaunchKernelGGL(AttentionScalarHeadQuadReadLaneHeadFinalizeWaveKeys, dim3(plan->launch.x, rows),
          dim3(plan->launch.threads), 0, stream, query, static_cast<const __half*>(keys),
          static_cast<const __half*>(values), mask, mask_words, output, position, blocks, counts,
          LIE_QWEN_ATTENTION_COMPACT_BLOCKS);
    } else {
      hipLaunchKernelGGL(AttentionScalarHeadQuadReadLaneHeadFinalize, dim3(plan->launch.x, rows),
          dim3(plan->launch.threads), 0, stream, query, static_cast<const __half*>(keys),
          static_cast<const __half*>(values), mask, mask_words, output, position, blocks, counts,
          LIE_QWEN_ATTENTION_COMPACT_BLOCKS);
    }
  } else if constexpr (softmax == HeadGroupSoftmax::readlane) {
    hipLaunchKernelGGL(AttentionScalarHeadQuadReadLaneProbability, dim3(plan->launch.x, rows), dim3(plan->launch.threads),
        0, stream, query, static_cast<const __half*>(keys), static_cast<const __half*>(values),
        mask, mask_words, output, position, blocks, counts, LIE_QWEN_ATTENTION_COMPACT_BLOCKS);
  } else if constexpr (group == 4) {
    hipLaunchKernelGGL(AttentionScalarHeadQuadCompact, dim3(plan->launch.x, rows), dim3(plan->launch.threads),
        0, stream, query, static_cast<const __half*>(keys), static_cast<const __half*>(values),
        mask, mask_words, output, position, blocks, counts, LIE_QWEN_ATTENTION_COMPACT_BLOCKS);
  } else if constexpr (group == 3) {
    hipLaunchKernelGGL(AttentionScalarHeadTripleCompact, dim3(plan->launch.x, rows), dim3(plan->launch.threads),
        0, stream, query, static_cast<const __half*>(keys), static_cast<const __half*>(values),
        mask, mask_words, output, position, blocks, counts, LIE_QWEN_ATTENTION_COMPACT_BLOCKS);
  } else {
    hipLaunchKernelGGL(AttentionScalarHeadPairCompact, dim3(plan->launch.x, rows), dim3(plan->launch.threads),
        0, stream, query, static_cast<const __half*>(keys), static_cast<const __half*>(values),
        mask, mask_words, output, position, blocks, counts, LIE_QWEN_ATTENTION_COMPACT_BLOCKS);
  }
  return true;
}

extern "C" bool lie_hip_qwen_attention_head_pair_compact(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* workspace, size_t workspace_bytes, void* handle) {
  return HeadGroupCompact<2>(plan, query, keys, values, mask, mask_words, output,
                                position, workspace, workspace_bytes, handle);
}

extern "C" bool lie_hip_qwen_attention_head_triple_compact(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* workspace, size_t workspace_bytes, void* handle) {
  return HeadGroupCompact<3>(plan, query, keys, values, mask, mask_words, output,
                                position, workspace, workspace_bytes, handle);
}

extern "C" bool lie_hip_qwen_attention_head_quad_compact(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* workspace, size_t workspace_bytes, void* handle) {
  return HeadGroupCompact<4>(plan, query, keys, values, mask, mask_words, output,
                                position, workspace, workspace_bytes, handle);
}

extern "C" bool lie_hip_qwen_attention_head_six_compact(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* workspace, size_t workspace_bytes, void* handle) {
  return HeadGroupCompact<6>(plan, query, keys, values, mask, mask_words, output,
                                position, workspace, workspace_bytes, handle);
}

extern "C" bool lie_hip_qwen_attention_head_six_finalize(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* workspace, size_t workspace_bytes, void* handle) {
  return HeadGroupCompact<6, HeadGroupSoftmax::finalize>(plan, query, keys, values, mask, mask_words, output,
                                     position, workspace, workspace_bytes, handle);
}

extern "C" bool lie_hip_qwen_attention_head_quad_finalize(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* workspace, size_t workspace_bytes, void* handle) {
  return HeadGroupCompact<4, HeadGroupSoftmax::finalize>(plan, query, keys, values, mask, mask_words, output,
                                     position, workspace, workspace_bytes, handle);
}

extern "C" bool lie_hip_qwen_attention_head_six_finalize_wave_keys(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* workspace, size_t workspace_bytes, void* handle) {
  return HeadGroupCompact<6, HeadGroupSoftmax::finalize, true>(plan, query, keys, values, mask, mask_words, output,
                                     position, workspace, workspace_bytes, handle);
}

extern "C" bool lie_hip_qwen_attention_head_quad_readlane(const lie_qwen_attention_plan* plan,
               const float* query, const void* keys, const void* values,
               const uint32_t* mask, uint32_t mask_words, float* output,
               const uint32_t* position, void* workspace, size_t workspace_bytes, void* handle) {
  return HeadGroupCompact<4, HeadGroupSoftmax::readlane>(plan, query, keys, values, mask, mask_words, output,
                                     position, workspace, workspace_bytes, handle);
}
#else
extern "C" bool lie_hip_qwen_attention_head_triple(const lie_qwen_attention_plan*,
               const float*, const void*, const void*, const uint32_t*, uint32_t,
               float*, const uint32_t*, void*) {
  return false;
}

extern "C" bool lie_hip_qwen_attention_head_pair_compact(const lie_qwen_attention_plan*,
               const float*, const void*, const void*, const uint32_t*, uint32_t, float*,
               const uint32_t*, void*, size_t, void*) {
  return false;
}

extern "C" bool lie_hip_qwen_attention_head_triple_compact(const lie_qwen_attention_plan*,
               const float*, const void*, const void*, const uint32_t*, uint32_t, float*,
               const uint32_t*, void*, size_t, void*) {
  return false;
}

extern "C" bool lie_hip_qwen_attention_head_quad_compact(const lie_qwen_attention_plan*,
               const float*, const void*, const void*, const uint32_t*, uint32_t, float*,
               const uint32_t*, void*, size_t, void*) {
  return false;
}

extern "C" bool lie_hip_qwen_attention_head_six_compact(const lie_qwen_attention_plan*,
               const float*, const void*, const void*, const uint32_t*, uint32_t, float*,
               const uint32_t*, void*, size_t, void*) {
  return false;
}

extern "C" bool lie_hip_qwen_attention_head_six_finalize(const lie_qwen_attention_plan*,
               const float*, const void*, const void*, const uint32_t*, uint32_t, float*,
               const uint32_t*, void*, size_t, void*) {
  return false;
}

extern "C" bool lie_hip_qwen_attention_head_six_finalize_wave_keys(const lie_qwen_attention_plan*,
               const float*, const void*, const void*, const uint32_t*, uint32_t, float*,
               const uint32_t*, void*, size_t, void*) {
  return false;
}

extern "C" bool lie_hip_qwen_attention_head_quad_readlane(const lie_qwen_attention_plan*,
               const float*, const void*, const void*, const uint32_t*, uint32_t, float*,
               const uint32_t*, void*, size_t, void*) {
  return false;
}

extern "C" bool lie_hip_qwen_attention_head_quad_finalize(const lie_qwen_attention_plan*,
               const float*, const void*, const void*, const uint32_t*, uint32_t, float*,
               const uint32_t*, void*, size_t, void*) {
  return false;
}

extern "C" bool lie_hip_qwen_attention_head_pair(const lie_qwen_attention_plan*,
               const float*, const void*, const void*, const uint32_t*, uint32_t,
               float*, const uint32_t*, void*) {
  return false;
}
#endif

extern "C" bool lie_hip_qwen_attention_wmma(const float* q, const float* gate,
                         const void* k_cache_buffer, const void* v_cache_buffer,
                         const uint32_t* mask, uint32_t mask_words,
                         float* out, uint32_t n_tokens,
                         uint32_t start_pos, uint32_t heads,
                         uint32_t kv_heads, uint32_t d,
                         uint32_t ratio, void* stream_handle,
                         bool last_only, lie_attention_refusal* refusal) {
  const auto stream=static_cast<hipStream_t>(stream_handle);
  const auto* k_cache=static_cast<const __half*>(k_cache_buffer);
  const auto* v_cache=static_cast<const __half*>(v_cache_buffer);

  lie_qwen_attention_plan plan{};
  if(!lie_qwen_attention_wmma_plan(n_tokens,start_pos,heads,kv_heads,d,ratio,
      mask_words,mask!=nullptr,last_only,LIE_LONG_CONTEXT_WMMA!=0,&plan,refusal))return false;
  if(!q||!k_cache||!v_cache||!out)return false;
  const dim3 grid(plan.launch.x,plan.launch.y,plan.launch.z);
  const uint32_t first_group=plan.first_query_group;
  if(plan.sparse) {
#if LIE_LONG_CONTEXT_WMMA
    if(plan.mask_capacity==kWmmaLongMaskWords) {
      if(plan.late_v) {
        hipLaunchKernelGGL((WmmaCausalAttentionKernel<4,kWmmaKeys,true,true,kWmmaLongMaskWords>),
            grid,dim3(plan.launch.threads),0,stream,q,gate,k_cache,v_cache,mask,mask_words,out,start_pos,n_tokens,first_group);
      } else {
        hipLaunchKernelGGL((WmmaCausalAttentionKernel<4,kWmmaKeys,true,false,kWmmaLongMaskWords>),
            grid,dim3(plan.launch.threads),0,stream,q,gate,k_cache,v_cache,mask,mask_words,out,start_pos,n_tokens,first_group);
      }
      return true;
    }
#endif
    if(plan.late_v) {
      hipLaunchKernelGGL((WmmaCausalAttentionKernel<4,kWmmaKeys,true,true>),
          grid,dim3(plan.launch.threads),0,stream,q,gate,k_cache,v_cache,mask,mask_words,out,start_pos,n_tokens,first_group);
    } else {
      hipLaunchKernelGGL((WmmaCausalAttentionKernel<4,kWmmaKeys,true>),
          grid,dim3(plan.launch.threads),0,stream,q,gate,k_cache,v_cache,mask,mask_words,out,start_pos,n_tokens,first_group);
    }
    return true;
  }
#if defined(LIE_QWEN_ATTENTION_ORDERED_DENSE_GFX1151) && LIE_QWEN_ATTENTION_ORDERED_DENSE_GFX1151
  if (plan.ordered_dense_k16) {
    hipLaunchKernelGGL((WmmaCausalAttentionKernel<kWmmaQueryRows,kWmmaKeys,false,false,kWmmaMaxMaskWords,true>),
        grid,dim3(plan.launch.threads),0,stream,q,gate,k_cache,v_cache,mask,mask_words,out,start_pos,n_tokens,first_group);
    return true;
  }
#endif
  hipLaunchKernelGGL((WmmaCausalAttentionKernel<kWmmaQueryRows,kWmmaKeys,false>),
      grid,dim3(plan.launch.threads),0,stream,q,gate,k_cache,v_cache,mask,mask_words,out,start_pos,n_tokens,first_group);
  return true;
}

#if defined(LIE_QWEN_ATTENTION_ORDERED_DENSE_GFX1151) && LIE_QWEN_ATTENTION_ORDERED_DENSE_GFX1151
extern "C" bool lie_hip_qwen_q4_final_dense_queries(const float* q, const float* gate,
    const void* k, const void* v, float* out, void* stream) {
  if (!q || !gate || !k || !v || !out) return false;
  // Original ordered dense attention at logical query groups 120 through 127.
  hipLaunchKernelGGL((WmmaCausalAttentionKernel<16,16,false,false,kWmmaMaxMaskWords,true>),
      dim3(8,12,1), dim3(256), 0, static_cast<hipStream_t>(stream), q, gate,
      static_cast<const __half*>(k), static_cast<const __half*>(v), nullptr, 0,
      out, 0, 2048, 120);
  return hipGetLastError() == hipSuccess;
}
#endif
