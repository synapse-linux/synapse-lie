// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#include "lie/hip_qwen_attention.h"
#include "indexer.hpp"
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
