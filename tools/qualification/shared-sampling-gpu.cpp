// SPDX-License-Identifier: MIT
// Fixed-operand reference/owned HIP comparisons; no model or performance run.
#include "lie/hip_gpu_sampling.h"
#include "src/models/qwen/hip/ops/token.hpp"
#include <hip/hip_runtime.h>
#include <hipcub/hipcub.hpp>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
static void check(hipError_t s){if(s!=hipSuccess)throw std::runtime_error(hipGetErrorString(s));}
static void good(lie_status s,const lie_error&e){if(s!=LIE_OK)throw std::runtime_error(e.message);}
static void need(bool b,const char*s){if(!b)throw std::runtime_error(s);}
struct Buffer{void*base;void*data;size_t bytes;};
struct Owner{
 std::vector<Buffer> buffers;bool closed=false;bool*retirement=nullptr;
 explicit Owner(bool*status):retirement(status){buffers.reserve(32);}
 Buffer take(size_t n){void*p=nullptr;n=std::max(n,size_t(1));auto rc=hipMalloc(&p,n+512);Buffer b{p,p?static_cast<char*>(p)+256:nullptr,n};if(p)buffers.push_back(b);check(rc);check(hipMemset(p,0xa5,n+512));return b;}
 bool close(){if(closed)return true;bool ok=hipDeviceSynchronize()==hipSuccess;std::vector<Buffer> failed;failed.reserve(buffers.size());for(auto b:buffers)if(hipFree(b.base)!=hipSuccess){ok=false;failed.push_back(b);}buffers.swap(failed);closed=buffers.empty();if(retirement)*retirement&=ok;return ok;}
 ~Owner(){if(!closed)(void)close();}
};
static std::vector<unsigned char> get(Buffer b){std::vector<unsigned char>x(b.bytes+512);check(hipMemcpy(x.data(),b.base,x.size(),hipMemcpyDeviceToHost));return x;}
static bool guards(const std::vector<unsigned char>&x){return std::all_of(x.begin(),x.begin()+256,[](auto v){return v==0xa5;})&&std::all_of(x.end()-256,x.end(),[](auto v){return v==0xa5;});}
static size_t differences(const std::vector<unsigned char>&a,const std::vector<unsigned char>&b){need(a.size()==b.size(),"Different byte spans");size_t n=0;for(size_t i=0;i<a.size();++i)n+=a[i]!=b[i];return n;}
struct Work{
 gufo::hip::GpuSamplingWorkspace old;
 lie_gpu_sampling_workspace view{};
 std::vector<Buffer> comparable;Buffer temporary{};
 Work(Owner&o,size_t n){
  auto take=[&](size_t bytes){auto b=o.take(bytes);comparable.push_back(b);return b.data;};
  old.vocab_size=n;old.penalty_capacity=8;
  old.adjusted_logits=static_cast<float*>(take(n*4));old.sorted_logits=static_cast<float*>(take(n*4));
  old.token_ids=static_cast<uint32_t*>(take(n*4));old.sorted_token_ids=static_cast<uint32_t*>(take(n*4));
  old.penalties=static_cast<lie_sampling_penalty*>(take(8*sizeof(lie_sampling_penalty)));
  old.draft_candidate_ids=static_cast<uint32_t*>(take(8*4));old.draft_candidate_probabilities=static_cast<float*>(take(8*4));
  old.speculative_accepted=static_cast<uint32_t*>(take(4));
  check(hipcub::DeviceRadixSort::SortPairsDescending(nullptr,old.sort_temp_storage_bytes,old.adjusted_logits,old.sorted_logits,old.token_ids,old.sorted_token_ids,n));
  temporary=o.take(old.sort_temp_storage_bytes);old.sort_temp_storage=temporary.data;
  view={old.adjusted_logits,old.sorted_logits,old.token_ids,old.sorted_token_ids,old.penalties,old.draft_candidate_ids,old.draft_candidate_probabilities,old.speculative_accepted,old.sort_temp_storage,old.sort_temp_storage_bytes,n,8};
 }
};
struct Case{std::string op;size_t n=0,rows=1,scratch=0;unsigned pattern=0,policy=0,penalty=0,draw=0;};
static std::map<std::string,size_t> expected;
static void kernel(const char*n,size_t times=1){expected[n]+=2*times;}
static gufo::hip::GpuSamplingParameters parameters(const Case&c){
 gufo::hip::GpuSamplingParameters p;p.temperature=0.8f;p.uniform=c.draw?0.999999999:0;
 if(c.op=="sample"){
  if(c.policy==0)p.temperature=0;
  if(c.policy==1)p.top_k=1;
  if(c.policy==2)p.min_p=0.02f;
  if(c.policy==3){p.top_k=7;p.top_p=0.9f;}
  if(c.policy==4){p.min_p=0.05f;p.min_keep=2;}
  if(c.policy==5)p.top_p=0.9f;
 }else if(c.op=="spec"){
  if(c.policy==1){p.top_k=7;p.top_p=0.9f;}
  if(c.policy==2){p.min_p=0.05f;p.min_keep=2;}
  if(c.policy==3)p.min_p=0.02f;
 }
 if(c.penalty){p.repeat_penalty=1.2f;p.frequency_penalty=0.15f;p.presence_penalty=-0.1f;}
 return p;
}
static bool run(const Case&c,bool&detector,bool&retired){
 Owner o(&retired);auto input=o.take(std::max(size_t(1),c.n*c.rows)*4);
 const size_t outputs=std::max(c.rows,size_t(1));auto a=o.take(outputs*4),b=o.take(outputs*4),aa=o.take(4),ab=o.take(4);
 std::vector<float> logits(std::max(size_t(1),c.n*c.rows));uint32_t seed=0x87651523u;
 for(size_t i=0;i<logits.size();++i){seed^=seed<<13;seed^=seed>>17;seed^=seed<<5;logits[i]=(int(seed%401)-200)*0.03125f;if(c.pattern==1)logits[i]=i%3?2.0f:-2.0f;if(c.pattern==2)logits[i]=i%2?NAN:INFINITY;}
 check(hipMemcpy(input.data,logits.data(),logits.size()*4,hipMemcpyHostToDevice));auto before=get(input);
 Buffer sa=o.take(std::max(size_t(1),c.scratch)*4),sb=o.take(std::max(size_t(1),c.scratch)*4);
 lie_error e{};size_t different=0;bool intact=true;
 if(c.op=="argmax"){
  gufo::hip::LaunchGPUArgmax(static_cast<float*>(input.data),static_cast<uint32_t*>(a.data),c.n);
  good(lie_hip_gpu_argmax(static_cast<float*>(input.data),static_cast<uint32_t*>(b.data),c.n,nullptr,&e),e);kernel("ArgmaxKernel");
 }else if(c.op=="batch"){
  gufo::hip::LaunchBatchedGPUArgmax(static_cast<float*>(input.data),static_cast<uint32_t*>(a.data),c.rows,c.n,{static_cast<float*>(sa.data),c.scratch},nullptr);
  good(lie_hip_gpu_batched_argmax(static_cast<float*>(input.data),static_cast<uint32_t*>(b.data),c.rows,c.n,static_cast<float*>(sb.data),c.scratch,nullptr,&e),e);
  if(c.rows&&c.n){size_t parts=(c.n-1)/4096+1;kernel("BatchedArgmaxKernel",parts>1&&c.rows<=c.scratch/(2*parts)?2:1);}
 }else{
  Work wa(o,c.n),wb(o,c.n);auto p=parameters(c);
  lie_gpu_sampling_parameters cp{p.temperature,p.top_k,p.top_p,p.min_p,p.min_keep,p.repeat_penalty,p.frequency_penalty,p.presence_penalty,p.uniform};
  std::vector<lie_sampling_penalty> penalties;
  if(c.penalty)for(uint32_t i=0;i<std::min(c.n,size_t(3));++i)penalties.push_back({i,i+1,i%2});
  bool order=p.top_k>0||p.top_p<1||(p.min_p>0&&p.min_keep>1);
  if(c.op=="sort"){
   gufo::hip::LaunchGPUSortLogits(static_cast<float*>(input.data),&wa.old);
   good(lie_hip_gpu_sort_logits(static_cast<float*>(input.data),&wb.view,nullptr,&e),e);kernel("PrepareCandidateLogitsKernel");
  }else{
   if(!penalties.empty()||order)kernel("PrepareSamplingKernel");
   if(!penalties.empty())kernel("ApplySparsePenaltiesKernel");
   if(c.op=="sample"){
    gufo::hip::LaunchGPUSampling(static_cast<float*>(input.data),static_cast<uint32_t*>(a.data),c.n,p,penalties.data(),penalties.size(),&wa.old);
    good(lie_hip_gpu_sampling(static_cast<float*>(input.data),static_cast<uint32_t*>(b.data),c.n,&cp,penalties.data(),penalties.size(),&wb.view,nullptr,&e),e);
    kernel(p.temperature<=0||(p.top_k==1&&p.min_keep<=1)?"ArgmaxKernel":order?"SortedSamplingKernel":"LinearSamplingKernel");
   }else{
    std::vector<uint32_t> ids={0,0,uint32_t(c.n/2),uint32_t(c.n-1),uint32_t(c.n+1)};
    std::vector<float> probabilities(5,0.2f);uint32_t draft=c.n/2;float mass=0;
    for(size_t i=0;i<ids.size();++i)if(ids[i]==draft)mass+=probabilities[i];
    const double accept=c.draw?0.999999999:0,residual=c.draw?0.95:0.2;
    gufo::hip::LaunchGPUSpeculativeSampling(static_cast<float*>(input.data),static_cast<uint32_t*>(a.data),static_cast<uint32_t*>(aa.data),c.n,p,draft,mass,ids.data(),probabilities.data(),ids.size(),accept,residual,penalties.data(),penalties.size(),&wa.old);
    good(lie_hip_gpu_speculative_sampling(static_cast<float*>(input.data),static_cast<uint32_t*>(b.data),static_cast<uint32_t*>(ab.data),c.n,&cp,draft,mass,ids.data(),probabilities.data(),ids.size(),accept,residual,penalties.data(),penalties.size(),&wb.view,nullptr,&e),e);
    kernel("ScatterDraftProbabilitiesKernel");
    if(order)kernel("SortedSpeculativeSamplingKernel");
    else if(c.n>=16384&&c.n<=256*4096){kernel("SpeculativeSegmentMaxKernel");kernel("SpeculativeSegmentWeightsKernel");kernel("SpeculativeSegmentResidualKernel");kernel("SpeculativeSegmentSelectKernel");}
    else kernel("LinearSpeculativeSamplingKernel");
   }
  }
  check(hipGetLastError());check(hipDeviceSynchronize());
  for(size_t i=0;i<wa.comparable.size();++i){auto x=get(wa.comparable[i]),y=get(wb.comparable[i]);different+=differences(x,y);intact&=guards(x)&&guards(y);}
  intact&=guards(get(wa.temporary))&&guards(get(wb.temporary));
  need(wa.old.sort_temp_storage_bytes==wb.view.sort_temp_storage_bytes,"Different SDK scratch extents");
 }
 check(hipGetLastError());check(hipDeviceSynchronize());
 auto x=get(a),y=get(b),ax=get(aa),ay=get(ab),sx=get(sa),sy=get(sb);
 different+=differences(x,y)+differences(ax,ay)+differences(sx,sy);
 intact&=guards(x)&&guards(y)&&guards(ax)&&guards(ay)&&guards(sx)&&guards(sy)&&get(input)==before;
 size_t oracle=0;
 if(c.op=="argmax"||(c.op=="batch"&&c.n&&c.rows)){
  for(size_t row=0;row<c.rows;++row){float best=-INFINITY;uint32_t id=UINT32_MAX;
   for(size_t j=0;j<c.n;++j)if(std::isfinite(logits[row*c.n+j])&&logits[row*c.n+j]>best){best=logits[row*c.n+j];id=j;}
   uint32_t actual=0;std::memcpy(&actual,x.data()+256+row*4,4);oracle+=actual!=id;
  }
 }
 if(!detector){auto corrupt=y;corrupt[256]^=1;detector=differences(x,corrupt)!=0;}
 bool closed=o.close();retired&=closed;
 std::printf("{\"operation\":\"%s\",\"vocab\":%zu,\"rows\":%zu,\"scratch\":%zu,\"pattern\":%u,\"policy\":%u,\"penalties\":%u,\"draw\":%u,\"different_bytes\":%zu,\"argmax_oracle_mismatches\":%zu,\"guards_inputs_intact\":%s,\"closed\":%s}\n",c.op.c_str(),c.n,c.rows,c.scratch,c.pattern,c.policy,c.penalty,c.draw,different,oracle,intact?"true":"false",closed?"true":"false");
 return !different&&!oracle&&intact&&closed;
}
int main(int argc,char**argv){
 if(argc==2&&std::strcmp(argv[1],"--build-info")==0){std::puts("{\"synthetic\":true,\"model_inference\":false,\"performance_assessed\":false,\"target\":\"gfx1151\",\"module\":\"shared-sampling14\"}");return 0;}
 if(argc!=2||std::strcmp(argv[1],"--qualify"))return 2;
 bool complete=false,detector=false,retired=true;size_t cases=0,failures=0;
 try{
  hipDeviceProp_t prop{};check(hipGetDeviceProperties(&prop,0));need(std::strncmp(prop.gcnArchName,"gfx1151",7)==0&&prop.warpSize==32,"Unexpected target");
  auto test=[&](Case c){++cases;if(!run(c,detector,retired))++failures;};
  for(size_t n:{size_t(0),size_t(1),size_t(257),size_t(4096),size_t(4097),size_t(16384),size_t(248320)})for(unsigned pattern=0;pattern<3;++pattern)test({"argmax",n,1,0,pattern});
  for(size_t n:{size_t(0),size_t(1),size_t(4096),size_t(4097),size_t(248320)})for(size_t rows:{size_t(0),size_t(1),size_t(7)})for(unsigned scratch=0;scratch<3;++scratch)for(unsigned pattern=0;pattern<3;++pattern){size_t parts=n?1+(n-1)/4096:0;size_t count=scratch==0?0:2*parts*rows-(scratch==1&&parts&&rows?1:0);test({"batch",n,rows,count,pattern});}
  for(size_t n:{size_t(1),size_t(257),size_t(16383),size_t(16384),size_t(16385),size_t(248320),size_t(1048576),size_t(1048577)}){
   for(unsigned pattern=0;pattern<3;++pattern){
    test({"sort",n,1,0,pattern});
    if(n<=248320)for(unsigned policy=0;policy<6;++policy)for(unsigned penalty=0;penalty<2;++penalty)for(unsigned draw=0;draw<2;++draw)test({"sample",n,1,0,pattern,policy,penalty,draw});
    for(unsigned policy=0;policy<4;++policy)for(unsigned penalty=0;penalty<2;++penalty)for(unsigned draw=0;draw<2;++draw)test({"spec",n,1,0,pattern,policy,penalty,draw});
   }
  }
  complete=true;
 }catch(const std::exception&e){std::fprintf(stderr,"Shared sampling fixture: %s\n",e.what());}
 std::printf("{\"synthetic\":true,\"model_inference\":false,\"performance_assessed\":false,\"complete\":%s,\"cases\":%zu,\"failed_cases\":%zu,\"detector_verified\":%s,\"retired\":%s,\"expected_launches\":{",complete?"true":"false",cases,failures,detector?"true":"false",retired?"true":"false");
 bool comma=false;for(const auto&[n,count]:expected){std::printf("%s\"%s\":%zu",comma?",":"",n.c_str(),count);comma=true;}std::puts("}}");
 return complete&&cases==996&&failures==0&&detector&&retired&&expected.size()==14?0:1;
}
