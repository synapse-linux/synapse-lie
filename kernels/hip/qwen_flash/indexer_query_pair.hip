// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Derived from the preserved SelectScoreKernel at gufo-org/gufo
// f783fedb9bea2ec7de941f6da4e02f4a4596b29e. Full MIT notice is retained in
// third_party/gufo/LICENSE. Only adjacent-query key reuse is new here.
#include "lie/qwen_indexer_pair.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cstddef>

#ifndef LIE_INDEXER_QUERY_REUSE
#define LIE_INDEXER_QUERY_REUSE 2
#endif
#if LIE_INDEXER_QUERY_REUSE != 2 && LIE_INDEXER_QUERY_REUSE != 4 && LIE_INDEXER_QUERY_REUSE != 8
#error "Indexer query reuse must be two, four or eight"
#endif
#ifndef LIE_INDEXER_PLAN_MAKE
#define LIE_INDEXER_PLAN_MAKE lie_qwen_indexer_pair_plan_make
#endif

namespace lie::qwen_hip::attention {
// External declaration binds the exact original compiled mark function.
__global__ void SelectMarkKernel(std::uint32_t*,const float*,const std::uint32_t*,
    std::uint32_t,std::uint32_t,std::uint32_t,std::uint32_t,std::uint32_t);
}
namespace {
__global__ void IndexerQueryPairScore(const float* __restrict__ q,
    const __half* __restrict__ blocks,float* __restrict__ scores,
    std::uint32_t n,const std::uint32_t* __restrict__ start,
    std::uint32_t first,std::uint32_t ratio,std::uint32_t budget,
    std::uint32_t max_blocks) {
#pragma clang fp reassociate(off)
  const unsigned base=blockIdx.x*LIE_INDEXER_QUERY_REUSE;
  const unsigned last=min(base+LIE_INDEXER_QUERY_REUSE-1,n-1);
  const unsigned final_complete=(*start+first+last+1)/ratio;
  const unsigned b=blockIdx.y*blockDim.x+threadIdx.x;
  if (base>=n || final_complete<=budget || b>=final_complete) return;
#if defined(LIE_INDEXER_FLOAT_CARRY) && LIE_INDEXER_FLOAT_CARRY
  // Convert each original F16 value exactly once; retain the native F32 tree.
  float key[128];
#pragma unroll
  for(unsigned i=0;i<128;++i)
    key[i]=__half2float(blocks[std::size_t{b}*128+i]);
#else
  // Carry original F16 key bits, as the native compiled mixed-FMA path does.
  // There is no F32 query narrowing; conversion at each use is exact.
  __half key[128];
#pragma unroll
  for(unsigned i=0;i<128;++i)
    key[i]=blocks[std::size_t{b}*128+i];
#endif
  // Explicit instances keep each query address uniform, as in the native
  // scorer. A loop-carried index under divergent continues vectorizes query
  // loads. The key is shared; each query keeps its native causal/F32 tree.
#if LIE_INDEXER_QUERY_REUSE == 2
#pragma unroll 2
#else
#pragma unroll LIE_INDEXER_QUERY_REUSE
#endif
  for(unsigned which=0;which<LIE_INDEXER_QUERY_REUSE;++which) {
    // The value is identical in every active lane, including divergent tails.
    const unsigned t=__builtin_amdgcn_readfirstlane(base+which);
    if(t>=n) continue;
    const unsigned complete=(*start+first+t+1)/ratio;
    if(complete<=budget || b>=complete) continue;
    float total=0.0F;
#pragma unroll
    for(unsigned h=0;h<4;++h) {
      const float* query=q+(std::size_t{t}*4+h)*128;
      float partial[32];
#pragma unroll
      for(unsigned lane=0;lane<32;++lane) {
        float dot=0.0F;
#pragma unroll
        for(unsigned i=0;i<4;++i)
#if defined(LIE_INDEXER_FLOAT_CARRY) && LIE_INDEXER_FLOAT_CARRY
          dot=fmaf(query[lane+i*32],key[lane+i*32],dot);
#else
          dot=fmaf(query[lane+i*32],__half2float(key[lane+i*32]),dot);
#endif
        partial[lane]=dot;
        if((lane+1)%16==0) __builtin_amdgcn_sched_barrier(0);
      }
#pragma unroll
      for(unsigned delta=16;delta;delta>>=1) {
#pragma unroll
        for(unsigned lane=0;lane<delta;++lane)
          partial[lane]+=partial[lane+delta];
      }
      total+=fmaxf(partial[0],0.0F);
    }
    scores[std::size_t{t}*max_blocks+b]=total;
    // Preserve the native one-query accumulator lifetime; keep only the key
    // across instances. This is a compiler scheduling anchor, not a GPU sync.
    __builtin_amdgcn_sched_barrier(0);
  }
}
}

#if !defined(LIE_INDEXER_SCORE_ONLY) || !LIE_INDEXER_SCORE_ONLY
extern "C" bool lie_hip_qwen_indexer_pair(const lie_qwen_indexer_pair_binding* b,
                                              void* stream_handle) {
  lie_qwen_indexer_plan p{};
  if(!LIE_INDEXER_PLAN_MAKE(b,&p)) return false;
  const auto stream=static_cast<hipStream_t>(stream_handle);
  hipLaunchKernelGGL(IndexerQueryPairScore,dim3(p.score.x,p.score.y),dim3(256),0,stream,
      b->query,static_cast<const __half*>(b->keys),b->scores,b->rows,b->position,
      b->first_token,b->ratio,b->budget,b->max_blocks);
  hipLaunchKernelGGL(lie::qwen_hip::attention::SelectMarkKernel,
      dim3(p.mark.x),dim3(256),0,stream,b->mask,b->scores,b->position,b->first_token,
      b->ratio,b->budget,b->mask_words,b->max_blocks);
  return true;
}
#endif
