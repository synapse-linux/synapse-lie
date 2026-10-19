// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Original selected launcher bodies. HIP submissions are recorded only;
// this oracle performs no kernel arithmetic or model/device execution.
#ifndef LIE_QWEN_ATTENTION_LAUNCH_REFERENCE_HPP
#define LIE_QWEN_ATTENTION_LAUNCH_REFERENCE_HPP
#include "lie/qwen_attention.h"
#include "lie/qwen_device_rope.h"
#include <algorithm>
#include <cstdint>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>
namespace lie::attention_reference {
using hipStream_t=void*;
struct __half {std::uint16_t storage;};
namespace qwen::vision {using DeviceRope=lie_qwen_device_rope;}
struct dim3 {std::uint32_t x,y,z;dim3(std::uint32_t a=1,std::uint32_t b=1,std::uint32_t c=1):x(a),y(b),z(c){}};
struct Launch {std::string kernel;dim3 grid,block;std::uint32_t last_integer;};
inline std::vector<Launch> launches;
template<class... Args> void record(const char* kernel,dim3 grid,dim3 block,Args... args) {
    std::uint32_t last=0;
    if constexpr(sizeof...(Args)>0) {
        using T=std::tuple_element_t<sizeof...(Args)-1,std::tuple<Args...>>;
        if constexpr(std::is_integral_v<T>)last=std::get<sizeof...(Args)-1>(std::tuple{args...});
    }
    launches.push_back({kernel,grid,block,last});
}
#define hipLaunchKernelGGL(kernel,grid,block,shared,stream,...) ((void)(stream),record(#kernel,grid,block,__VA_ARGS__))
constexpr std::uint32_t kThreads=256;
constexpr std::uint32_t kSelectHeads=4,kSelectDim=128;
constexpr std::uint32_t kWmmaQueryHeads=24,kWmmaKvHeads=2,kWmmaHeadDim=256,kWmmaRatio=4;
constexpr std::uint32_t kWmmaGqa=12,kWmmaHeads=2,kWmmaQueryRows=16,kWmmaKeys=16;
constexpr std::uint32_t kWmmaMaxMaskWords=2048,kWmmaLongMaskWords=8192;
void UnpackQGate(const float* qg, std::uint32_t qg_stride, float* q,
                 float* gate, float* k, float* v, std::uint32_t n_tokens,
                 std::uint32_t heads, std::uint32_t d, std::uint32_t kv_width,
                 hipStream_t stream) {
  hipLaunchKernelGGL(UnpackQGateKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, qg, qg_stride, q, gate, k, v, heads, d, kv_width);
}

bool PrepareAttention(const float* packed, std::uint32_t stride,
                      const float* q_gamma, const float* k_gamma, float* q,
                      float* gate, __half* k_cache, __half* v_cache,
                      std::uint32_t n_tokens, std::uint32_t heads,
                      std::uint32_t kv_heads, std::uint32_t d,
                      std::uint32_t rotary_dim, const std::uint32_t* start_pos,
                      float theta, float eps, hipStream_t stream,
                      const qwen::vision::DeviceRope* rope, bool prefill) {
  if (d == 0 || d > 256 || rotary_dim == 0 || rotary_dim > d ||
      rotary_dim % 2 != 0 || heads == 0 || kv_heads == 0 ||
      stride < static_cast<std::size_t>(2) * (heads + kv_heads) * d) {
    return false;
  }
  if (n_tokens == 0)
    return true;
  if (!prefill && n_tokens < 32) {
    hipLaunchKernelGGL((PrepareAttentionKernel<1>),
                       dim3(n_tokens, heads + kv_heads), dim3(kThreads), 0,
                       stream, packed, stride, q_gamma, k_gamma, q, gate,
                       k_cache, v_cache, heads, kv_heads, d, rotary_dim,
                       start_pos, theta, eps, rope);
  } else {
    hipLaunchKernelGGL((PrepareAttentionKernel<4>),
                       dim3(n_tokens, (heads + kv_heads + 3) / 4),
                       dim3(kThreads), 0, stream, packed, stride, q_gamma,
                       k_gamma, q, gate, k_cache, v_cache, heads, kv_heads, d,
                       rotary_dim, start_pos, theta, eps, rope);
  }
  return true;
}

void Rope(float* x, std::uint32_t n_tokens, std::uint32_t heads,
          std::uint32_t d, std::uint32_t rotary_dim,
          const std::uint32_t* start_pos, float theta, hipStream_t stream,
          const qwen::vision::DeviceRope* rope) {
  hipLaunchKernelGGL(RopeKernel, dim3(n_tokens), dim3(kThreads), 0, stream, x,
                     heads, d, rotary_dim, start_pos, theta, rope);
}

void StoreKv(const float* src, __half* cache, std::uint32_t n_tokens,
             std::uint32_t row_dim, const std::uint32_t* start_pos,
             hipStream_t stream) {
  hipLaunchKernelGGL(StoreKvKernel, dim3(n_tokens), dim3(kThreads), 0, stream,
                     src, cache, row_dim, start_pos);
}

void StoreRows(const float* src, float* dst, std::uint32_t n_tokens,
               std::uint32_t row_dim, const std::uint32_t* start_pos,
               std::uint32_t capacity, hipStream_t stream) {
  hipLaunchKernelGGL(StoreRowsKernel, dim3(n_tokens), dim3(kThreads), 0, stream,
                     src, dst, row_dim, start_pos, capacity);
}

void PoolIndexerBlocks(const float* raw_keys, const float* gamma,
                       __half* blocks, const std::uint32_t* first_block,
                       const std::uint32_t* start_pos, std::uint32_t n_tokens,
                       std::uint32_t grid_blocks, std::uint32_t ratio,
                       std::uint32_t dim, std::uint32_t rotary_dim, float theta,
                       float eps, std::uint32_t capacity, hipStream_t stream,
                       const qwen::vision::DeviceRope* rope) {
  if (grid_blocks == 0) {
    return;
  }
  hipLaunchKernelGGL(PoolBlocksKernel, dim3(grid_blocks), dim3(kThreads), 0,
                     stream, raw_keys, gamma, blocks, first_block, start_pos,
                     n_tokens, ratio, dim, rotary_dim, theta, eps, capacity,
                     rope);
}

void SelectBlocks(const float* q, const __half* blocks, std::uint32_t* mask,
                  float* scores, std::uint32_t n_tokens,
                  const std::uint32_t* start_pos, std::uint32_t first_token,
                  std::uint32_t heads, std::uint32_t dim, std::uint32_t ratio,
                  std::uint32_t budget, std::uint32_t mask_words,
                  std::uint32_t max_blocks, hipStream_t stream) {
  if (heads != kSelectHeads || dim != kSelectDim) {
    return;
  }
  // Grids are sized by max_blocks so a captured decode graph replays at any
  // position; blocks past the live range return at once.
  const dim3 grid(n_tokens, (max_blocks + kThreads - 1) / kThreads);
  hipLaunchKernelGGL(SelectScoreKernel, grid, dim3(kThreads), 0, stream, q,
                     blocks, scores, n_tokens, start_pos, first_token, ratio,
                     budget, max_blocks);
  hipLaunchKernelGGL(SelectMarkKernel, dim3(n_tokens), dim3(kThreads), 0,
                     stream, mask, scores, start_pos, first_token, ratio,
                     budget, mask_words, max_blocks);
}

void Attention(const float* q, const __half* k_cache, const __half* v_cache,
               const std::uint32_t* mask, std::uint32_t mask_words, float* out,
               float* partials, std::uint32_t splits, std::uint32_t n_tokens,
               const std::uint32_t* start_pos, std::uint32_t heads,
               std::uint32_t kv_heads, std::uint32_t d, std::uint32_t ratio,
               hipStream_t stream) {
  if (d != 256) {
    return;  // the kernel is written for the model's 256-wide heads
  }
  const std::uint32_t z = partials != nullptr ? std::max(splits, 1u) : 1u;
  hipLaunchKernelGGL(AttentionKernel, dim3(heads, n_tokens, z), dim3(kThreads),
                     0, stream, q, k_cache, v_cache, mask, mask_words, out,
                     partials, start_pos, heads, kv_heads, d, ratio);
  if (z > 1) {
    hipLaunchKernelGGL(AttentionMergeKernel, dim3(heads, n_tokens),
                       dim3(kThreads), 0, stream, partials, out, heads, d, z);
  }
}

bool WmmaCausalAttention(const float* q, const float* gate,
                         const __half* k_cache, const __half* v_cache,
                         const std::uint32_t* mask, std::uint32_t mask_words,
                         float* out, std::uint32_t n_tokens,
                         std::uint32_t start_pos, std::uint32_t heads,
                         std::uint32_t kv_heads, std::uint32_t d,
                         std::uint32_t ratio, hipStream_t stream,
                         bool last_only, lie_attention_refusal* refusal) {
  if (refusal) *refusal = LIE_ATTENTION_REFUSAL_NONE;
  if (heads != kWmmaQueryHeads || kv_heads != kWmmaKvHeads ||
      d != kWmmaHeadDim || ratio != kWmmaRatio || n_tokens == 0) {
    if (refusal) *refusal = LIE_ATTENTION_REFUSAL_GEOMETRY;
    return false;
  }
  // Keep the original workspace for short visible frontiers, regardless
  // of allocation pitch. A long specialization owns its larger storage.
  const bool short_mask = mask == nullptr ||
      lie_attention_mask_span_fits(start_pos, n_tokens, ratio, mask_words,
                                    kWmmaMaxMaskWords);
  if (!short_mask) {
#if LIE_REFERENCE_LONG_CONTEXT_WMMA
    if (!lie_attention_mask_span_fits(start_pos, n_tokens, ratio, mask_words,
                                      kWmmaLongMaskWords)) {
      if (refusal) *refusal = LIE_ATTENTION_REFUSAL_MASK_PITCH;
      return false;
    }
#else
    if (refusal) *refusal = LIE_ATTENTION_REFUSAL_MASK_PITCH;
    return false;
#endif
  }
  if (mask != nullptr) {
    constexpr std::uint32_t kPackedQueries = 4;
    const std::uint32_t first_group =
        last_only ? (n_tokens - 1) / kPackedQueries : 0;
    const dim3 grid(
        (n_tokens + kPackedQueries - 1) / kPackedQueries - first_group,
        kWmmaKvHeads);
#if LIE_REFERENCE_LONG_CONTEXT_WMMA
    if (!short_mask) {
      // Only long visible spans pay for 32 local words and an 8192-word
      // union. Key gathering/reduction order is identical to the short path.
      if (start_pos >= 65536) {
        hipLaunchKernelGGL(
            (WmmaCausalAttentionKernel<kPackedQueries, kWmmaKeys, true, true,
                                       kWmmaLongMaskWords>),
            grid, dim3(kThreads), 0, stream, q, gate, k_cache, v_cache, mask,
            mask_words, out, start_pos, n_tokens, first_group);
      } else {
        hipLaunchKernelGGL(
            (WmmaCausalAttentionKernel<kPackedQueries, kWmmaKeys, true, false,
                                       kWmmaLongMaskWords>),
            grid, dim3(kThreads), 0, stream, q, gate, k_cache, v_cache, mask,
            mask_words, out, start_pos, n_tokens, first_group);
      }
      return true;
    }
#endif
    // At deep sparse windows, staging the current V before fetching the
    // next one shortens their overlapping register lifetimes.
    if (start_pos >= 65536) {
      hipLaunchKernelGGL(
          (WmmaCausalAttentionKernel<kPackedQueries, kWmmaKeys, true, true>),
          grid, dim3(kThreads), 0, stream, q, gate, k_cache, v_cache, mask,
          mask_words, out, start_pos, n_tokens, first_group);
    } else {
      hipLaunchKernelGGL(
          (WmmaCausalAttentionKernel<kPackedQueries, kWmmaKeys, true>), grid,
          dim3(kThreads), 0, stream, q, gate, k_cache, v_cache, mask,
          mask_words, out, start_pos, n_tokens, first_group);
    }
    return true;
  }
  const std::uint32_t first_group =
      last_only ? (n_tokens - 1) / kWmmaQueryRows : 0;
  const dim3 grid(
      (n_tokens + kWmmaQueryRows - 1) / kWmmaQueryRows - first_group,
      kWmmaKvHeads * (kWmmaGqa / kWmmaHeads));
  hipLaunchKernelGGL(
      (WmmaCausalAttentionKernel<kWmmaQueryRows, kWmmaKeys, false>), grid,
      dim3(kThreads), 0, stream, q, gate, k_cache, v_cache, mask, mask_words,
      out, start_pos, n_tokens, first_group);
  return true;
}
#undef hipLaunchKernelGGL
}
#endif
