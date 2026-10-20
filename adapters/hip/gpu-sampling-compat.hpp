// SPDX-License-Identifier: MIT
// Upstream types stay in this adapter. Numerical bodies and plans belong to LIE.
#ifndef LIE_GPU_SAMPLING_COMPAT_HPP
#define LIE_GPU_SAMPLING_COMPAT_HPP
#include "lie/hip_gpu_sampling.h"
namespace gufo::hip {
namespace {
lie_gpu_sampling_parameters LieSamplingParameters(const GpuSamplingParameters&p){
 return {p.temperature,p.top_k,p.top_p,p.min_p,p.min_keep,p.repeat_penalty,p.frequency_penalty,p.presence_penalty,p.uniform};
}
lie_gpu_sampling_workspace LieSamplingWorkspace(GpuSamplingWorkspace*w){
 if(!w)return {};
 return {w->adjusted_logits,w->sorted_logits,w->token_ids,w->sorted_token_ids,w->penalties,w->draft_candidate_ids,w->draft_candidate_probabilities,w->speculative_accepted,w->sort_temp_storage,w->sort_temp_storage_bytes,w->vocab_size,w->penalty_capacity};
}
void LieSamplingStatus(lie_status s,const lie_error&e){
 if(s==LIE_INVALID)throw std::invalid_argument(e.message);
 if(s!=LIE_OK)throw std::runtime_error(e.message);
}
}
void LaunchGPUArgmax(const float*logits,std::uint32_t*out,std::size_t n,hipStream_t stream){
 lie_error e{};LieSamplingStatus(lie_hip_gpu_argmax(logits,out,n,stream,&e),e);
}
void LaunchBatchedGPUArgmax(const float*logits,std::uint32_t*out,std::size_t rows,std::size_t n,std::span<float>scratch,hipStream_t stream){
 lie_error e{};LieSamplingStatus(lie_hip_gpu_batched_argmax(logits,out,rows,n,scratch.data(),scratch.size(),stream,&e),e);
}
void LaunchGPUSortLogits(const float*logits,GpuSamplingWorkspace*w,hipStream_t stream){
 auto view=LieSamplingWorkspace(w);lie_error e{};
 const auto s=lie_hip_gpu_sort_logits(logits,w?&view:nullptr,stream,&e);
 if(w)w->sort_temp_storage_bytes=view.sort_temp_storage_bytes;
 LieSamplingStatus(s,e);
}
void LaunchGPUSampling(const float*logits,std::uint32_t*out,std::size_t n,const GpuSamplingParameters&p,
 const sampling::TokenPenalty*penalties,std::size_t count,GpuSamplingWorkspace*w,hipStream_t stream){
 auto view=LieSamplingWorkspace(w);const auto parameters=LieSamplingParameters(p);lie_error e{};
 const auto s=lie_hip_gpu_sampling(logits,out,n,&parameters,penalties,count,w?&view:nullptr,stream,&e);
 if(w)w->sort_temp_storage_bytes=view.sort_temp_storage_bytes;
 LieSamplingStatus(s,e);
}
void LaunchGPUSpeculativeSampling(const float*logits,std::uint32_t*out,std::uint32_t*accepted,std::size_t n,
 const GpuSamplingParameters&p,std::uint32_t draft,float probability,const std::uint32_t*ids,
 const float*probabilities,std::size_t drafts,double accept,double residual,
 const sampling::TokenPenalty*penalties,std::size_t count,GpuSamplingWorkspace*w,hipStream_t stream){
 auto view=LieSamplingWorkspace(w);const auto parameters=LieSamplingParameters(p);lie_error e{};
 const auto s=lie_hip_gpu_speculative_sampling(logits,out,accepted,n,&parameters,draft,probability,ids,probabilities,drafts,accept,residual,penalties,count,w?&view:nullptr,stream,&e);
 if(w)w->sort_temp_storage_bytes=view.sort_temp_storage_bytes;
 LieSamplingStatus(s,e);
}
} // namespace gufo::hip
#endif
