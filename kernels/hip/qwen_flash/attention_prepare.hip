// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#include "lie/hip_qwen_attention.h"
#include "attention_prepare.hpp"
using namespace lie::qwen_hip::attention;

extern "C" bool lie_hip_qwen_attention_unpack(const float* qg, uint32_t qg_stride, float* q,
                 float* gate, float* k, float* v, uint32_t n_tokens,
                 uint32_t heads, uint32_t d, uint32_t kv_width,
                 void* stream_handle) {
  const auto stream=static_cast<hipStream_t>(stream_handle);
  lie_qwen_launch_grid plan{};
  const uint64_t width=uint64_t(heads)*d;
  if(!qg||!q||!gate||(k&&!v)||width>UINT32_MAX||uint64_t(qg_stride)<2*width+(k?2*uint64_t(kv_width):0)||
     !lie_qwen_rows_launch_plan(n_tokens,heads,d,&plan))return false;

  hipLaunchKernelGGL(UnpackQGateKernel, dim3(plan.x,plan.y,plan.z), dim3(plan.threads), 0,
                     stream, qg, qg_stride, q, gate, k, v, heads, d, kv_width);

  return true;
}

extern "C" bool lie_hip_qwen_attention_prepare(const float* packed, uint32_t stride,
                      const float* q_gamma, const float* k_gamma, float* q,
                      float* gate, void* k_cache_buffer, void* v_cache_buffer,
                      uint32_t n_tokens, uint32_t heads,
                      uint32_t kv_heads, uint32_t d,
                      uint32_t rotary_dim, const uint32_t* start_pos,
                      float theta, float eps, void* stream_handle,
                      const lie_qwen_device_rope* rope, bool prefill) {
  const auto stream=static_cast<hipStream_t>(stream_handle);
  auto* k_cache=static_cast<__half*>(k_cache_buffer);
  auto* v_cache=static_cast<__half*>(v_cache_buffer);

  lie_qwen_attention_plan plan{};
  if(!lie_qwen_attention_prepare_plan(n_tokens,stride,heads,kv_heads,d,rotary_dim,prefill,&plan))return false;
  if(plan.noop)return true;
  if(!packed||(heads&&(!q||!gate))||!k_cache||!v_cache||!start_pos)return false;
  if (plan.heads_per_block==1) {
    hipLaunchKernelGGL((PrepareAttentionKernel<1>),
                       dim3(plan.launch.x,plan.launch.y,plan.launch.z), dim3(plan.launch.threads), 0,
                       stream, packed, stride, q_gamma, k_gamma, q, gate,
                       k_cache, v_cache, heads, kv_heads, d, rotary_dim,
                       start_pos, theta, eps, rope);
  } else {
    hipLaunchKernelGGL((PrepareAttentionKernel<4>),
                       dim3(plan.launch.x,plan.launch.y,plan.launch.z),
                       dim3(plan.launch.threads), 0, stream, packed, stride, q_gamma,
                       k_gamma, q, gate, k_cache, v_cache, heads, kv_heads, d,
                       rotary_dim, start_pos, theta, eps, rope);
  }
  return true;
}

extern "C" bool lie_hip_qwen_attention_rope(float* x, uint32_t n_tokens, uint32_t heads,
          uint32_t d, uint32_t rotary_dim,
          const uint32_t* start_pos, float theta, void* stream_handle,
          const lie_qwen_device_rope* rope) {
  const auto stream=static_cast<hipStream_t>(stream_handle);
  lie_qwen_launch_grid plan{};
  if(!x||!start_pos||rotary_dim>d||rotary_dim%2||
     !lie_qwen_rows_launch_plan(n_tokens,heads,d,&plan))return false;

  hipLaunchKernelGGL(RopeKernel, dim3(plan.x,plan.y,plan.z), dim3(plan.threads), 0, stream, x,
                     heads, d, rotary_dim, start_pos, theta, rope);

  return true;
}

extern "C" bool lie_hip_qwen_attention_store_kv(const float* src, void* cache_buffer, uint32_t n_tokens,
             uint32_t row_dim, const uint32_t* start_pos,
             void* stream_handle) {
  const auto stream=static_cast<hipStream_t>(stream_handle);
  auto* cache=static_cast<__half*>(cache_buffer);
  lie_qwen_launch_grid plan{};
  if(!src||!cache||!start_pos||!lie_qwen_rows_launch_plan(n_tokens,row_dim,1,&plan))return false;

  hipLaunchKernelGGL(StoreKvKernel, dim3(plan.x,plan.y,plan.z), dim3(plan.threads), 0, stream,
                     src, cache, row_dim, start_pos);

  return true;
}
