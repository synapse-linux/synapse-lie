// SPDX-License-Identifier: MIT
// Original adapter entrypoints -> owned C ABI recorder. CPU only; no HIP call.
#include "src/models/qwen/hip/ops/token.hpp"
#include "hip/gpu-sampling-compat.hpp"
#include <cassert>
#include <cstring>
#include <cstdio>
#include <limits>
struct Record {
 int op=0;const float*logits=nullptr;uint32_t*out=nullptr,*accepted=nullptr;
 size_t n=0,rows=0,count=0,drafts=0,scratch_count=0;
 float*scratch=nullptr;const lie_sampling_penalty*penalties=nullptr;
 const uint32_t*ids=nullptr;const float*probabilities=nullptr;
 void*stream=nullptr;lie_gpu_sampling_parameters parameters{};
 lie_gpu_sampling_workspace workspace{};bool null_workspace=false;
 uint32_t draft=0;float probability=0;double accept=0,residual=0;
} rec;
static lie_status status=LIE_OK;
static lie_status result(lie_error*e){if(e)std::strcpy(e->message,"recorded failure");return status;}
static void workspace(lie_gpu_sampling_workspace*w){rec.null_workspace=!w;if(w){rec.workspace=*w;w->sort_temp_storage_bytes=777;}}
extern "C" lie_status lie_hip_gpu_argmax(const float*l,uint32_t*o,size_t n,void*s,lie_error*e){rec.op=1;rec.logits=l;rec.out=o;rec.n=n;rec.stream=s;return result(e);}
extern "C" lie_status lie_hip_gpu_batched_argmax(const float*l,uint32_t*o,size_t rows,size_t n,float*x,size_t count,void*s,lie_error*e){rec.op=2;rec.logits=l;rec.out=o;rec.n=n;rec.rows=rows;rec.scratch=x;rec.scratch_count=count;rec.stream=s;return result(e);}
extern "C" lie_status lie_hip_gpu_sort_logits(const float*l,lie_gpu_sampling_workspace*w,void*s,lie_error*e){rec.op=3;rec.logits=l;rec.stream=s;workspace(w);return result(e);}
extern "C" lie_status lie_hip_gpu_sampling(const float*l,uint32_t*o,size_t n,const lie_gpu_sampling_parameters*p,const lie_sampling_penalty*pen,size_t count,lie_gpu_sampling_workspace*w,void*s,lie_error*e){rec.op=4;rec.logits=l;rec.out=o;rec.n=n;rec.parameters=*p;rec.penalties=pen;rec.count=count;rec.stream=s;workspace(w);return result(e);}
extern "C" lie_status lie_hip_gpu_speculative_sampling(const float*l,uint32_t*o,uint32_t*a,size_t n,const lie_gpu_sampling_parameters*p,uint32_t d,float prob,const uint32_t*ids,const float*probs,size_t drafts,double accept,double residual,const lie_sampling_penalty*pen,size_t count,lie_gpu_sampling_workspace*w,void*s,lie_error*e){rec.op=5;rec.logits=l;rec.out=o;rec.accepted=a;rec.n=n;rec.parameters=*p;rec.draft=d;rec.probability=prob;rec.ids=ids;rec.probabilities=probs;rec.drafts=drafts;rec.accept=accept;rec.residual=residual;rec.penalties=pen;rec.count=count;rec.stream=s;workspace(w);return result(e);}
static void equal(const gufo::hip::GpuSamplingWorkspace&a,const lie_gpu_sampling_workspace&b){
 assert(a.adjusted_logits==b.adjusted_logits&&a.sorted_logits==b.sorted_logits&&a.token_ids==b.token_ids&&a.sorted_token_ids==b.sorted_token_ids&&a.penalties==b.penalties&&a.draft_candidate_ids==b.draft_candidate_ids&&a.draft_candidate_probabilities==b.draft_candidate_probabilities&&a.speculative_accepted==b.speculative_accepted&&a.sort_temp_storage==b.sort_temp_storage&&a.vocab_size==b.vocab_size&&a.penalty_capacity==b.penalty_capacity);
}
static void equal(const gufo::hip::GpuSamplingParameters&a,const lie_gpu_sampling_parameters&b){
 assert(a.temperature==b.temperature&&a.top_k==b.top_k&&a.top_p==b.top_p&&a.min_p==b.min_p&&a.min_keep==b.min_keep&&a.repeat_penalty==b.repeat_penalty&&a.frequency_penalty==b.frequency_penalty&&a.presence_penalty==b.presence_penalty&&a.uniform==b.uniform);
}
int main(){
 using namespace gufo::hip;
 float values[8]={};uint32_t ids[8]={};lie_sampling_penalty penalties[2]={{1,2,1},{4,7,0}};int storage=0;
 GpuSamplingWorkspace w;w.adjusted_logits=values;w.sorted_logits=values+1;w.token_ids=ids;w.sorted_token_ids=ids+1;w.penalties=penalties;w.draft_candidate_ids=ids+2;w.draft_candidate_probabilities=values+2;w.speculative_accepted=ids+3;w.sort_temp_storage=&storage;w.sort_temp_storage_bytes=43;w.vocab_size=248320;w.penalty_capacity=17;
 GpuSamplingParameters p;p.temperature=0.7f;p.top_k=13;p.top_p=0.95f;p.min_p=0.05f;p.min_keep=7;p.repeat_penalty=1.2f;p.frequency_penalty=0.4f;p.presence_penalty=-0.3f;p.uniform=0.123456789123;
 auto stream=reinterpret_cast<hipStream_t>(&storage);
 LaunchGPUArgmax(values,ids,17,stream);assert(rec.op==1&&rec.logits==values&&rec.out==ids&&rec.n==17&&rec.stream==stream);
 LaunchBatchedGPUArgmax(values,ids,7,248320,{values,8},stream);assert(rec.op==2&&rec.rows==7&&rec.n==248320&&rec.scratch==values&&rec.scratch_count==8&&rec.stream==stream);
 LaunchGPUSortLogits(values,&w,stream);assert(rec.op==3&&w.sort_temp_storage_bytes==777);equal(w,rec.workspace);assert(rec.workspace.sort_temp_storage_bytes==43);
 LaunchGPUSampling(values,ids,248320,p,penalties,2,&w,stream);assert(rec.op==4&&rec.penalties==penalties&&rec.count==2&&rec.stream==stream);equal(p,rec.parameters);equal(w,rec.workspace);
 LaunchGPUSpeculativeSampling(values,ids,ids+1,248320,p,13,0.25f,ids+2,values+2,3,0.123456789,0.987654321,penalties,2,&w,stream);
 assert(rec.op==5&&rec.accepted==ids+1&&rec.draft==13&&rec.probability==0.25f&&rec.ids==ids+2&&rec.probabilities==values+2&&rec.drafts==3&&rec.accept==0.123456789&&rec.residual==0.987654321&&rec.count==2);equal(p,rec.parameters);equal(w,rec.workspace);
 status=LIE_INVALID;bool invalid=false;try{LaunchGPUSortLogits(values,nullptr,stream);}catch(const std::invalid_argument&){invalid=true;}assert(invalid&&rec.null_workspace);
 status=LIE_BACKEND_FAILED;bool backend=false;w.sort_temp_storage_bytes=1;try{LaunchGPUSampling(values,ids,248320,p,penalties,2,&w,stream);}catch(const std::runtime_error&){backend=true;}assert(backend&&w.sort_temp_storage_bytes==777);
 std::puts("CPU adapter projection/error checks passed; no GPU or model inference.");
}
