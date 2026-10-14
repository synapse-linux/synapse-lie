/* SPDX-License-Identifier: MIT
 *
 * Derived from Gufo ds4_rocm_indexer_topk.hip.hpp at
 * f783fedb9bea2ec7de941f6da4e02f4a4596b29e.
 * Copyright (c) 2026 gufo contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 */
/* Numerical subset only. Original signed keys, prefix compression, ballot
 * histograms and1024-key radix sort; no upstream allocator/context/executor.
 * LIE adaptations: causal score/selection strides, pool4 expansion/tail,
 * original destructive score marking, non-finite scalar semantics, streaming
 * keys beyond32768 pools. No score arithmetic, quantization or KV change.
 * This selector has executed on the original-model GPU path; the separate
 * hierarchical selector design remains unimplemented. */
namespace glm53_index {
__device__ __forceinline__ static uint32_t topk_float_ordered_key(float v) {
  uint32_t u = __float_as_uint(v);
  // Match the numeric comparator: +0 and -0 tie, then lower index wins.
  if ((u & 0x7fffffffu) == 0u)
    u = 0u;
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ static uint64_t topk_pack_key(float v,
                                                         uint32_t idx) {
  return ((uint64_t)topk_float_ordered_key(v) << 32u) |
         (uint64_t)(0xffffffffu - idx);
}

/* Exactly the original strict-comparison loop, including NaN/-Inf behavior.
 * It is used only when a score is non-finite; the unchanged control kernel
 * remains available for component comparison and scalar decode. */
__device__ static void scalar_nonfinite(int32_t *selected,float *scores,
    unsigned visible) {
    unsigned pools=visible/4;
    for(unsigned slot=0;slot<512;++slot) {
        unsigned best=0;for(unsigned row=1;row<pools;++row)if(scores[row]>scores[best])best=row;
        for(unsigned j=0;j<4;++j)selected[slot*4+j]=static_cast<int32_t>(best*4+j);
        scores[best]=-INFINITY;
    }
    for(unsigned j=0;j<3;++j)selected[2048+j]=j<visible%4?static_cast<int32_t>(visible-visible%4+j):-1;
}

template<uint32_t MAX_N,uint32_t THREADS,bool RESIDENT,bool PREVIEW=false>
__global__ static void partial_topk(int32_t *selected,float *scores,
    uint32_t position,uint32_t score_stride) {
  constexpr uint32_t threads=THREADS,waves=threads/32,cap=1024;
  constexpr uint32_t unroll_items=RESIDENT?MAX_N/threads:1;
  using Sort=hipcub::BlockRadixSort<uint64_t,threads,cap/threads>;
  __shared__ typename Sort::TempStorage sort_storage;
  __shared__ uint32_t histogram[waves][16];
  __shared__ uint64_t key_and[waves],key_or[waves];
  __shared__ int digit_shift;
  __shared__ uint64_t candidates[cap],prefix,prefix_mask;
  __shared__ uint32_t remaining,above_total,done,output_count,nonfinite;
  const uint32_t tid=threadIdx.x,lane=tid&31u,wave=tid>>5u;
  const uint32_t token=blockIdx.x,visible=position+token+1,n=visible/4;
  scores+=uint64_t(token)*score_stride;selected+=uint64_t(token)*2051;
  if(visible<=2048) {
    for(uint32_t i=tid;i<visible;i+=threads)selected[i]=static_cast<int32_t>(i);
    return;
  }
  const uint32_t items=RESIDENT?MAX_N/threads:(n+threads-1)/threads;
  uint64_t input_keys[RESIDENT?MAX_N/threads:1];
  if(tid==0) {
    prefix=0;prefix_mask=0;remaining=512;above_total=0;
    done=0;output_count=0;nonfinite=0;
  }
  __syncthreads();
  bool local_nonfinite=false;
#pragma unroll unroll_items
  for(uint32_t item=0;item<items;++item) {
    const uint32_t i=item*threads+tid;
    if(i<n && !isfinite(scores[i]))local_nonfinite=true;
    if constexpr(RESIDENT)
      input_keys[item]=i<n?topk_pack_key(scores[i],i):0;
  }
  if(local_nonfinite)atomicOr(&nonfinite,1u);
  __syncthreads();
  if(nonfinite) {
    if(tid==0) {
      if constexpr(PREVIEW)selected[511*4]=-1;
      else scalar_nonfinite(selected,scores,visible);
    }
    return;
  }
  for(int shift=60;shift>=0;shift-=4) {
    uint64_t local_and=~uint64_t(0),local_or=0;
#pragma unroll unroll_items
    for(uint32_t item=0;item<items;++item) {
      const uint32_t i=item*threads+tid;
      uint64_t key;
      if constexpr(RESIDENT)key=input_keys[item];
      else key=i<n?topk_pack_key(scores[i],i):0;
      if(i<n && (key&prefix_mask)==prefix) {
        local_and&=key;local_or|=key;
      }
    }
#pragma unroll
    for(uint32_t offset=16;offset>0;offset>>=1) {
      local_and&=__shfl_down(local_and,offset,32);
      local_or|=__shfl_down(local_or,offset,32);
    }
    if(lane==0) {key_and[wave]=local_and;key_or[wave]=local_or;}
    __syncthreads();
    if(tid==0) {
      uint64_t all=~uint64_t(0),any=0;
#pragma unroll
      for(uint32_t w=0;w<waves;++w) {all&=key_and[w];any|=key_or[w];}
      const uint64_t different=all^any;
      digit_shift=different?int((63u-__clzll(different))&~3u):0;
      prefix_mask=digit_shift==60?0:~uint64_t(0)<<(digit_shift+4);
      prefix=any&prefix_mask;
    }
    __syncthreads();shift=digit_shift;
    uint32_t count=0;
#pragma unroll unroll_items
    for(uint32_t item=0;item<items;++item) {
      const uint32_t base=item*threads;
      const uint32_t i=base+tid;
      uint64_t key;
      if constexpr(RESIDENT)key=input_keys[item];
      else key=i<n?topk_pack_key(scores[i],i):0;
      const uint32_t digit=uint32_t(key>>shift)&15u;
      uint32_t mask=__ballot(i<n && (key&prefix_mask)==prefix);
      const uint32_t b0=__ballot(digit&1u),b1=__ballot(digit&2u);
      const uint32_t b2=__ballot(digit&4u),b3=__ballot(digit&8u);
      if(lane<16) {
        mask&=(lane&1u)?b0:~b0;mask&=(lane&2u)?b1:~b1;
        mask&=(lane&4u)?b2:~b2;mask&=(lane&8u)?b3:~b3;
        count+=__popc(mask);
      }
    }
    if(lane<16)histogram[wave][lane]=count;
    __syncthreads();
    uint32_t bin_count=0;
    if(tid<16) {
#pragma unroll
      for(uint32_t w=0;w<waves;++w)bin_count+=histogram[w][tid];
    }
    uint32_t suffix=bin_count;
#pragma unroll
    for(uint32_t offset=1;offset<32;offset<<=1)
      suffix+=__shfl_down(suffix,offset,32);
    const uint32_t above=suffix-bin_count;
    if(tid<16 && above<remaining && suffix>=remaining) {
      prefix|=uint64_t(tid)<<shift;prefix_mask|=uint64_t(15)<<shift;
      remaining-=above;above_total+=above;done=above_total+bin_count<=cap;
    }
    __syncthreads();if(done)break;
  }
  for(uint32_t i=tid;i<cap;i+=threads)candidates[i]=0;
  __syncthreads();
#pragma unroll unroll_items
  for(uint32_t item=0;item<items;++item) {
    const uint32_t base=item*threads;
    const uint32_t i=base+tid;
    uint64_t key;
    if constexpr(RESIDENT)key=input_keys[item];
    else key=i<n?topk_pack_key(scores[i],i):0;
    const bool keep=i<n && key>=prefix;
    const uint32_t mask=__ballot(keep);
    uint32_t offset=0;
    if(lane==0 && mask)offset=atomicAdd(&output_count,__popc(mask));
    offset=__shfl(offset,0,32);
    if(keep) {
      const uint32_t rank=__popc(mask&((1u<<lane)-1u));
      candidates[offset+rank]=key;
    }
  }
  __syncthreads();
  uint64_t keys[cap/threads];
#pragma unroll
  for(uint32_t j=0;j<cap/threads;++j)keys[j]=candidates[tid*(cap/threads)+j];
  Sort(sort_storage).SortDescending(keys);
#pragma unroll
  for(uint32_t j=0;j<cap/threads;++j) {
    const uint32_t index=tid*(cap/threads)+j;
    if(index<512) {
      const uint32_t pool_id=0xffffffffu-uint32_t(keys[j]);
      for(uint32_t r=0;r<4;++r)selected[index*4+r]=static_cast<int32_t>(pool_id*4+r);
      if constexpr(!PREVIEW)scores[pool_id]=-INFINITY;
    }
  }
  if(tid<3)selected[2048+tid]=tid<visible%4?static_cast<int32_t>(visible-visible%4+tid):-1;
}
} // namespace glm53_index

static lie_status index_select_batch_checked(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *selected,lie_glm53_gpu_buffer *scores,
    uint32_t position,uint32_t capacity,uint32_t tokens,bool reference,
    bool preview,int strategy_override,lie_error *e) {
    lie_status s=owned(g,e);if(s!=LIE_OK)return s;
    lie_glm53_index_plan p;
    s=lie_glm53_index_plan_make(capacity,position,tokens,&p,e);if(s!=LIE_OK)return s;
    if(strategy_override>=0) {
        if(strategy_override>GLM_INDEX_RADIX_STREAM)
            return fail(e,LIE_INVALID,"Invalid Flash selection strategy override");
        p.strategy=static_cast<uint32_t>(strategy_override);
    }
    if(!has(g,selected,p.selected_bytes,true) || !has(g,scores,p.score_bytes,true) ||
       overlaps(selected,scores) || (reinterpret_cast<uintptr_t>(selected->data)&3) ||
       (reinterpret_cast<uintptr_t>(scores->data)&3))
        return fail(e,LIE_INVALID,"Invalid Flash parallel selection buffers");
    if(reference || p.strategy==GLM_INDEX_DENSE)
        hipLaunchKernelGGL(index_select,dim3(tokens),dim3(1),0,g->stream,
            reinterpret_cast<int32_t *>(selected->data),scores->data,position,p.score_stride);
    else switch(p.strategy) {
    case GLM_INDEX_RADIX_8192:
        if(preview)hipLaunchKernelGGL((glm53_index::partial_topk<8192,256,true,true>),
            dim3(tokens),dim3(256),0,g->stream,reinterpret_cast<int32_t *>(selected->data),
            scores->data,position,p.score_stride);
        else hipLaunchKernelGGL((glm53_index::partial_topk<8192,256,true>),
            dim3(tokens),dim3(256),0,g->stream,reinterpret_cast<int32_t *>(selected->data),
            scores->data,position,p.score_stride);break;
    case GLM_INDEX_RADIX_16384:
        if(preview)hipLaunchKernelGGL((glm53_index::partial_topk<16384,256,true,true>),
            dim3(tokens),dim3(256),0,g->stream,reinterpret_cast<int32_t *>(selected->data),
            scores->data,position,p.score_stride);
        else hipLaunchKernelGGL((glm53_index::partial_topk<16384,256,true>),
            dim3(tokens),dim3(256),0,g->stream,reinterpret_cast<int32_t *>(selected->data),
            scores->data,position,p.score_stride);break;
    case GLM_INDEX_RADIX_32768:
        if(preview)hipLaunchKernelGGL((glm53_index::partial_topk<32768,512,true,true>),
            dim3(tokens),dim3(512),0,g->stream,reinterpret_cast<int32_t *>(selected->data),
            scores->data,position,p.score_stride);
        else hipLaunchKernelGGL((glm53_index::partial_topk<32768,512,true>),
            dim3(tokens),dim3(512),0,g->stream,reinterpret_cast<int32_t *>(selected->data),
            scores->data,position,p.score_stride);break;
    case GLM_INDEX_RADIX_STREAM:
        if(preview)hipLaunchKernelGGL((glm53_index::partial_topk<0,512,false,true>),
            dim3(tokens),dim3(512),0,g->stream,reinterpret_cast<int32_t *>(selected->data),
            scores->data,position,p.score_stride);
        else hipLaunchKernelGGL((glm53_index::partial_topk<0,512,false>),
            dim3(tokens),dim3(512),0,g->stream,reinterpret_cast<int32_t *>(selected->data),
            scores->data,position,p.score_stride);break;
    default:return fail(e,LIE_INVALID,"Invalid Flash selection strategy");
    }
    return complete(g,e);
}
extern "C" lie_status lie_glm53_gpu_index_select_batch(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *selected,lie_glm53_gpu_buffer *scores,
    uint32_t position,uint32_t capacity,uint32_t tokens,lie_error *e) {
    return index_select_batch_checked(g,selected,scores,position,capacity,tokens,false,false,-1,e);
}
extern "C" lie_status lie_glm53_gpu_index_select_batch_reference(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *selected,lie_glm53_gpu_buffer *scores,
    uint32_t position,uint32_t capacity,uint32_t tokens,lie_error *e) {
    return index_select_batch_checked(g,selected,scores,position,capacity,tokens,true,false,-1,e);
}
#if LIE_GLM53_INDEX_WMMA
[[maybe_unused]] static lie_status index_select_batch_preview(lie_glm53_gpu *g,
    lie_glm53_gpu_buffer *selected,lie_glm53_gpu_buffer *scores,
    uint32_t position,uint32_t capacity,uint32_t tokens,lie_error *e) {
    return index_select_batch_checked(g,selected,scores,position,capacity,tokens,false,true,-1,e);
}
#endif
