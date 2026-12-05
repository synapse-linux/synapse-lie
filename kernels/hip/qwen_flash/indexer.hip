// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#include "lie/hip_qwen_attention.h"
#include "indexer.hpp"
#if LIE_QWEN_INDEXER_PARTITION_GFX1151
namespace lie::qwen_hip::attention {
#include "indexer_partition_body.inc"
#include "indexer_ordered_merge.inc"
}
#endif
using namespace lie::qwen_hip::attention;

extern "C" bool lie_hip_qwen_attention_store_rows(const float* src, float* dst, uint32_t n_tokens,
               uint32_t row_dim, const uint32_t* start_pos,
               uint32_t capacity, void* stream_handle) {
  const auto stream=static_cast<hipStream_t>(stream_handle);
  lie_qwen_launch_grid plan{};
  if(!src||!dst||!start_pos||!lie_qwen_rows_launch_plan(n_tokens,row_dim,1,&plan))return false;
  if(!capacity||(capacity&(capacity-1)))return false;

  hipLaunchKernelGGL(StoreRowsKernel, dim3(plan.x,plan.y,plan.z), dim3(plan.threads), 0, stream,
                     src, dst, row_dim, start_pos, capacity);

  return true;
}

extern "C" bool lie_hip_qwen_attention_pool(const float* raw_keys, const float* gamma,
                       void* blocks_buffer, const uint32_t* first_block,
                       const uint32_t* start_pos, uint32_t n_tokens,
                       uint32_t grid_blocks, uint32_t ratio,
                       uint32_t dim, uint32_t rotary_dim, float theta,
                       float eps, uint32_t capacity, void* stream_handle,
                       const lie_qwen_device_rope* rope) {
  const auto stream=static_cast<hipStream_t>(stream_handle);
  auto* blocks=static_cast<__half*>(blocks_buffer);

  lie_qwen_indexer_plan plan{};
  if(!lie_qwen_indexer_pool_plan(grid_blocks,ratio,dim,rotary_dim,capacity,&plan))return false;
  if(plan.noop)return true;
  if(!raw_keys||!gamma||!blocks||!first_block||!start_pos)return false;
  hipLaunchKernelGGL(PoolBlocksKernel, dim3(plan.score.x,plan.score.y,plan.score.z), dim3(plan.score.threads), 0,
                     stream, raw_keys, gamma, blocks, first_block, start_pos,
                     n_tokens, ratio, dim, rotary_dim, theta, eps, capacity,
                     rope);

  return true;
}

extern "C" bool lie_hip_qwen_attention_select(const float* q, const void* blocks_buffer, uint32_t* mask,
                  float* scores, uint32_t n_tokens,
                  const uint32_t* start_pos, uint32_t first_token,
                  uint32_t heads, uint32_t dim, uint32_t ratio,
                  uint32_t budget, uint32_t mask_words,
                  uint32_t max_blocks, void* stream_handle) {
  const auto stream=static_cast<hipStream_t>(stream_handle);
  const auto* blocks=static_cast<const __half*>(blocks_buffer);

  lie_qwen_indexer_plan plan{};
  if(!q||!blocks||!mask||!scores||!start_pos||
     !lie_qwen_indexer_select_plan(n_tokens,heads,dim,ratio,mask_words,max_blocks,&plan))return false;
  // Grids are sized by max_blocks so a captured decode graph replays at any
  // position; blocks past the live range return at once.
  const dim3 grid(plan.score.x,plan.score.y,plan.score.z);
  hipLaunchKernelGGL(SelectScoreKernel, grid, dim3(plan.score.threads), 0, stream, q,
                     blocks, scores, n_tokens, start_pos, first_token, ratio,
                     budget, max_blocks);
  hipLaunchKernelGGL(SelectMarkKernel, dim3(plan.mark.x,plan.mark.y,plan.mark.z), dim3(plan.mark.threads), 0,
                     stream, mask, scores, start_pos, first_token, ratio,
                     budget, mask_words, max_blocks);

  return true;
}

extern "C" bool lie_hip_qwen_attention_select_native_ordered(const float *query, const void *blocks,
    uint32_t *mask, float *scores, const uint32_t *position, uint32_t mask_words,
    uint32_t max_blocks, void *stream_handle) {
#if LIE_QWEN_INDEXER_PARTITION_GFX1151
  lie_qwen_indexer_plan plan{};
  if (!query || !blocks || !mask || !scores || !position ||
      reinterpret_cast<std::uintptr_t>(scores) % alignof(uint4) ||
      max_blocks != LIE_QWEN_INDEXER_NATIVE_ORDERED_MAX_BLOCKS ||
      !lie_qwen_indexer_select_plan(1, 4, 128, 4, mask_words, max_blocks, &plan)) return false;
  const auto stream = static_cast<hipStream_t>(stream_handle);
  hipLaunchKernelGGL(SelectScoreKernel, dim3(plan.score.x, plan.score.y, plan.score.z),
      dim3(plan.score.threads), 0, stream, query, static_cast<const __half*>(blocks),
      scores, 1, position, 0, 4, q2SelectBudget, max_blocks);
  hipLaunchKernelGGL(IndexerC1MarkOrdered64k, dim3(plan.mark.x, plan.mark.y, plan.mark.z),
      dim3(plan.mark.threads), 0, stream, mask, scores, position, mask_words, max_blocks);
  return true;
#else
  (void)query; (void)blocks; (void)mask; (void)scores; (void)position;
  (void)mask_words; (void)max_blocks; (void)stream_handle;
  return false;
#endif
}

extern "C" bool lie_hip_qwen_attention_select_partitioned(const float *query, const void *blocks,
    uint32_t *mask, float *scores, const uint32_t *position,
    const lie_qwen_indexer_partition_plan *plan, void *stream_handle) {
#if LIE_QWEN_INDEXER_PARTITION_GFX1151
  if (!query || !blocks || !mask || !scores || !position || !plan ||
      (plan->publish_word_scan && !plan->publish_ordered) ||
      reinterpret_cast<std::uintptr_t>(scores) % alignof(uint4)) return false;
  const auto stream = static_cast<hipStream_t>(stream_handle);
  auto* candidate_keys = reinterpret_cast<std::uint32_t*>(scores + plan->keys_offset);
  auto* candidate_ids = reinterpret_cast<std::uint32_t*>(scores + plan->ids_offset);
  hipLaunchKernelGGL(SelectScoreKernel, dim3(plan->score.x, plan->score.y, plan->score.z),
      dim3(plan->score.threads), 0, stream, query, static_cast<const __half*>(blocks),
      scores, 1, position, 0, 4, 512, plan->max_blocks);
  const dim3 partitions(plan->partitions.x, plan->partitions.y, plan->partitions.z);
  const dim3 partition_threads(plan->partitions.threads);
  if (plan->publish_word_scan) {
    hipLaunchKernelGGL(IndexerC1PartitionsWordScan, partitions, partition_threads, 0, stream,
        scores, position, candidate_keys, candidate_ids);
  } else {
    hipLaunchKernelGGL(IndexerC1Partitions, partitions, partition_threads, 0, stream,
        scores, position, candidate_keys, candidate_ids);
  }
  if (plan->publish_ordered) {
    // The rank pass has retired all reads of the original score row.
    auto* ordered = reinterpret_cast<std::uint32_t*>(scores);
    hipLaunchKernelGGL(IndexerC1PartitionMergeOrdered, dim3(plan->merge.x, plan->merge.y, plan->merge.z),
        dim3(plan->merge.threads), 0, stream, mask, position, candidate_keys, candidate_ids,
        plan->mask_words, ordered, ordered + q2SelectBudget);
  } else {
    hipLaunchKernelGGL(IndexerC1PartitionMerge, dim3(plan->merge.x, plan->merge.y, plan->merge.z),
        dim3(plan->merge.threads), 0, stream, mask, position, candidate_keys, candidate_ids, plan->mask_words);
  }
  return true;
#else
  (void)query; (void)blocks; (void)mask; (void)scores;
  (void)position; (void)plan; (void)stream_handle;
  return false;
#endif
}
