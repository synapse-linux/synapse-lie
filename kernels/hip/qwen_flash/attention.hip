// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#include "lie/hip_qwen_attention.h"
#include "attention.hpp"
using namespace lie::qwen_hip::attention;

extern "C" bool lie_hip_qwen_attention_scalar(const float* q, const void* k_cache_buffer, const void* v_cache_buffer,
               const uint32_t* mask, uint32_t mask_words, float* out,
               float* partials, uint32_t splits, uint32_t n_tokens,
               const uint32_t* start_pos, uint32_t heads,
               uint32_t kv_heads, uint32_t d, uint32_t ratio,
               void* stream_handle) {
  const auto stream=static_cast<hipStream_t>(stream_handle);
  const auto* k_cache=static_cast<const __half*>(k_cache_buffer);
  const auto* v_cache=static_cast<const __half*>(v_cache_buffer);

  lie_qwen_attention_plan plan{};
  if(!q||!k_cache||!v_cache||!out||!start_pos||(mask&&!mask_words)||
     !lie_qwen_attention_scalar_plan(n_tokens,heads,kv_heads,d,ratio,splits,partials!=nullptr,&plan))return false;
  const uint32_t z=plan.launch.z;
  hipLaunchKernelGGL(AttentionKernel, dim3(plan.launch.x,plan.launch.y,plan.launch.z), dim3(plan.launch.threads),
                     0, stream, q, k_cache, v_cache, mask, mask_words, out,
                     partials, start_pos, heads, kv_heads, d, ratio);
  if (plan.merge.x) {
    hipLaunchKernelGGL(AttentionMergeKernel, dim3(plan.merge.x,plan.merge.y,plan.merge.z),
                       dim3(plan.merge.threads), 0, stream, partials, out, heads, d, z);
  }

  return true;
}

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
