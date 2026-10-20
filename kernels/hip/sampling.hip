// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse C17 borrowed-span binding.
#include "lie/hip_gpu_sampling.h"
#include "sampling.hpp"
#include <hipcub/hipcub.hpp>
#include <cstdio>
namespace {
using namespace lie::gpu_sampling::hip;
lie_status invalid(lie_error *e,const char *s){if(e)std::snprintf(e->message,sizeof(e->message),"%s",s);return LIE_INVALID;}
lie_status sdk(hipError_t s,lie_error*e){if(s==hipSuccess)return LIE_OK;if(e)std::snprintf(e->message,sizeof(e->message),"GPU sampling: %s",hipGetErrorString(s));return LIE_BACKEND_FAILED;}
bool base(const lie_gpu_sampling_workspace*w,size_t n){return w&&w->vocab_size==n;}
bool sorted(const lie_gpu_sampling_workspace*w){return w->adjusted_logits&&w->sorted_logits&&w->token_ids&&w->sorted_token_ids&&w->sort_temp_storage;}
bool prepared(const lie_gpu_sampling_workspace*w,const lie_gpu_sampling_plan&p){return !p.prepare_logits||(w->adjusted_logits&&w->token_ids);}
lie_status sort(lie_gpu_sampling_workspace*w,size_t n,hipStream_t stream,lie_error*e){
 return sdk(hipcub::DeviceRadixSort::SortPairsDescending(w->sort_temp_storage,w->sort_temp_storage_bytes,w->adjusted_logits,w->sorted_logits,w->token_ids,w->sorted_token_ids,n,0,static_cast<int>(sizeof(float)*8U),stream),e);
}
void argmax(const float*logits,uint32_t*out,size_t n,hipStream_t stream){
 ArgmaxKernel<<<1,256,0,stream>>>(logits,out,n);
}
lie_status prepare(const float*logits,size_t n,const lie_gpu_sampling_parameters*p,
 const lie_sampling_penalty*penalties,size_t count,lie_gpu_sampling_workspace*w,
 const lie_gpu_sampling_plan&plan,hipStream_t stream,const float**selected,lie_error*e){
 *selected=logits;
 if(plan.prepare_logits){
  PrepareSamplingKernel<<<plan.prepare.x,256,0,stream>>>(logits,w->adjusted_logits,w->token_ids,n);
  *selected=w->adjusted_logits;
 }
 if(plan.apply_penalties){
  auto s=sdk(hipMemcpyAsync(w->penalties,penalties,count*sizeof(*penalties),hipMemcpyHostToDevice,stream),e);if(s)return s;
  ApplySparsePenaltiesKernel<<<plan.penalties.x,256,0,stream>>>(w->adjusted_logits,w->penalties,count,n,p->repeat_penalty,p->frequency_penalty,p->presence_penalty);
 }
 return LIE_OK;
}
}
extern "C" lie_status lie_hip_gpu_argmax(const float*logits,uint32_t*out,size_t n,void*queue,lie_error*e){
 if(!out||(n&&!logits)||n>UINT32_MAX||n>SIZE_MAX/sizeof(float))return invalid(e,"Invalid GPU argmax span");
 argmax(logits,out,n,static_cast<hipStream_t>(queue));return LIE_OK;
}
extern "C" lie_status lie_hip_gpu_batched_argmax(const float*logits,uint32_t*out,size_t rows,size_t n,float*scratch,size_t count,void*queue,lie_error*e){
 lie_gpu_sampling_plan p;if(!lie_gpu_sampling_argmax_plan_make(rows,n,count,&p))return invalid(e,"Invalid GPU batched argmax shape");
 if(p.route==LIE_GPU_SAMPLE_NONE)return LIE_OK;
 if(!logits||!out||(p.tiled_argmax&&!scratch))return invalid(e,"Invalid GPU batched argmax span");
 auto stream=static_cast<hipStream_t>(queue);
 if(p.tiled_argmax){
  auto*ids=reinterpret_cast<uint32_t*>(scratch+p.scratch_indices_offset);
  BatchedArgmaxKernel<true><<<dim3(p.first.x,p.first.y),256,0,stream>>>(logits,out,n,scratch,ids);
  BatchedArgmaxKernel<false,true><<<p.finish.x,256,0,stream>>>(scratch,out,p.partials,nullptr,ids);
 }else BatchedArgmaxKernel<><<<p.first.x,256,0,stream>>>(logits,out,n);
 return LIE_OK;
}
extern "C" lie_status lie_hip_gpu_sort_logits(const float*logits,lie_gpu_sampling_workspace*w,void*queue,lie_error*e){
 lie_gpu_sampling_plan p;
 if(!w||!logits||!sorted(w)||!lie_gpu_sampling_sort_plan_make(w->vocab_size,&p))return invalid(e,"Invalid GPU candidate sort");
 auto stream=static_cast<hipStream_t>(queue);
 PrepareCandidateLogitsKernel<<<p.prepare.x,256,0,stream>>>(logits,w->adjusted_logits,w->token_ids,w->vocab_size);
 return sort(w,w->vocab_size,stream,e);
}
extern "C" lie_status lie_hip_gpu_sampling(const float*logits,uint32_t*out,size_t n,
 const lie_gpu_sampling_parameters*p,const lie_sampling_penalty*penalties,size_t count,
 lie_gpu_sampling_workspace*w,void*queue,lie_error*e){
 lie_gpu_sampling_plan plan;
 if(!logits||!out||!w||!base(w,n)||(count&&(!penalties||!w->penalties))||
  !lie_gpu_sampling_plan_make(n,p,count,w->penalty_capacity,false,0,0,0,0,&plan)||
  !prepared(w,plan)||(plan.route==LIE_GPU_SAMPLE_SORTED&&!sorted(w)))return invalid(e,"Invalid GPU sampling launch");
 auto stream=static_cast<hipStream_t>(queue);const float*selected=nullptr;
 auto s=prepare(logits,n,p,penalties,count,w,plan,stream,&selected,e);if(s)return s;
 if(plan.route==LIE_GPU_SAMPLE_ARGMAX){argmax(selected,out,n,stream);return LIE_OK;}
 if(plan.route==LIE_GPU_SAMPLE_LINEAR){
  LinearSamplingKernel<<<1,256,0,stream>>>(selected,out,n,p->temperature,p->min_p,p->uniform);return LIE_OK;
 }
 s=sort(w,n,stream,e);if(s)return s;
 SortedSamplingKernel<<<1,256,0,stream>>>(w->sorted_logits,w->sorted_token_ids,out,n,p->temperature,p->top_k,p->top_p,p->min_p,p->min_keep,p->uniform);
 return LIE_OK;
}
extern "C" lie_status lie_hip_gpu_speculative_sampling(const float*logits,uint32_t*out,uint32_t*accepted,size_t n,
 const lie_gpu_sampling_parameters*p,uint32_t draft,float probability,const uint32_t*ids,const float*probabilities,
 size_t drafts,double accept_uniform,double residual_uniform,const lie_sampling_penalty*penalties,size_t count,
 lie_gpu_sampling_workspace*w,void*queue,lie_error*e){
 lie_gpu_sampling_plan plan;
 if(!logits||!out||!accepted||!w||!base(w,n)||!ids||!probabilities||
  !w->draft_candidate_ids||!w->draft_candidate_probabilities||
  (count&&(!penalties||!w->penalties))||
  !lie_gpu_sampling_plan_make(n,p,count,w->penalty_capacity,true,drafts,probability,accept_uniform,residual_uniform,&plan)||
  !prepared(w,plan)||!w->token_ids||
  (plan.needs_ordering&&!sorted(w))||
  (plan.route==LIE_GPU_SAMPLE_SEGMENTED&&(!w->sorted_logits||!w->sorted_token_ids)))return invalid(e,"Invalid GPU speculative sampling launch");
 auto stream=static_cast<hipStream_t>(queue);
 auto s=sdk(hipMemcpyAsync(w->draft_candidate_ids,ids,drafts*sizeof(uint32_t),hipMemcpyHostToDevice,stream),e);if(s)return s;
 s=sdk(hipMemcpyAsync(w->draft_candidate_probabilities,probabilities,drafts*sizeof(float),hipMemcpyHostToDevice,stream),e);if(s)return s;
 const float*selected=nullptr;s=prepare(logits,n,p,penalties,count,w,plan,stream,&selected,e);if(s)return s;
 if(plan.needs_ordering){s=sort(w,n,stream,e);if(s)return s;}
 // Same dead token-ID buffer reuse, zero/scatter order and duplicate summation.
 auto*dense=reinterpret_cast<float*>(w->token_ids);
 s=sdk(hipMemsetAsync(dense,0,n*sizeof(float),stream),e);if(s)return s;
 ScatterDraftProbabilitiesKernel<<<plan.scatter.x,256,0,stream>>>(w->draft_candidate_ids,w->draft_candidate_probabilities,drafts,dense,n);
 if(plan.route==LIE_GPU_SAMPLE_SEGMENTED){
  auto*scratch=reinterpret_cast<SpeculativeSegments*>(w->sorted_token_ids);
  static_assert(sizeof(SpeculativeSegments)<=16384*sizeof(uint32_t));
  auto*weights=w->sorted_logits;
  SpeculativeSegmentMaxKernel<<<256,128,0,stream>>>(selected,scratch,n);
  SpeculativeSegmentWeightsKernel<<<256,128,plan.shared_bytes,stream>>>(selected,weights,scratch,n,p->temperature,p->min_p);
  SpeculativeSegmentResidualKernel<<<256,128,plan.shared_bytes,stream>>>(weights,dense,scratch,n,draft,probability,accept_uniform,out,accepted);
  SpeculativeSegmentSelectKernel<<<1,256,plan.shared_bytes,stream>>>(weights,dense,scratch,n,residual_uniform,out,accepted);
 }else if(plan.route==LIE_GPU_SAMPLE_LINEAR){
  LinearSpeculativeSamplingKernel<<<1,256,0,stream>>>(selected,out,accepted,n,p->temperature,p->min_p,draft,probability,dense,accept_uniform,residual_uniform);
 }else {
  SortedSpeculativeSamplingKernel<<<1,256,0,stream>>>(w->sorted_logits,w->sorted_token_ids,out,accepted,n,p->temperature,p->top_k,p->top_p,p->min_p,p->min_keep,draft,probability,dense,accept_uniform,residual_uniform);
 }
 return LIE_OK;
}
