// SPDX-License-Identifier: MIT
// Fixed operands; original F16 weights and F32 inputs, no model inference.
#include "lie/hip_qwen_small.h"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>
static void check(hipError_t e) { if(e!=hipSuccess) throw std::runtime_error(hipGetErrorString(e)); }
static void require(bool b,const char *s) {if(!b)throw std::runtime_error(s);}
struct Owned {
 std::vector<void*> buffers; std::vector<hipGraph_t> graphs;
 std::vector<hipGraphExec_t> execs; std::vector<hipEvent_t> events;
 hipStream_t stream=nullptr;
 template<class T>T* take(size_t n){void*p=nullptr;check(hipMalloc(&p,n*sizeof(T)));buffers.push_back(p);return static_cast<T*>(p);}
 bool close(){bool ok=hipDeviceSynchronize()==hipSuccess;
  for(auto e:events)if(hipEventDestroy(e)!=hipSuccess)ok=false;
  for(auto e:execs)if(hipGraphExecDestroy(e)!=hipSuccess)ok=false;
  for(auto g:graphs)if(hipGraphDestroy(g)!=hipSuccess)ok=false;
  if(stream&&hipStreamDestroy(stream)!=hipSuccess)ok=false;
  for(void*p:buffers)if(hipFree(p)!=hipSuccess)ok=false;
  return ok;}
};
static uint32_t rng(uint32_t& x){x^=x<<13;x^=x>>17;x^=x<<5;return x;}
template<class T>static void put(T*d,const std::vector<T>&h){check(hipMemcpy(d,h.data(),h.size()*sizeof(T),hipMemcpyHostToDevice));}
template<class T>static std::vector<T> get(const T*d,size_t n){std::vector<T>v(n);check(hipMemcpy(v.data(),d,n*sizeof(T),hipMemcpyDeviceToHost));return v;}
static uint64_t diff(const std::vector<float>&a,const std::vector<float>&b){require(a.size()==b.size(),"Span mismatch");uint64_t n=0;for(size_t i=0;i<a.size();++i)n+=std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i]);return n;}
static void mode(bool candidate){require(setenv("LIE_QWEN_MTP_HC_DOWN8",candidate?"1":"0",1)==0,"Environment setup failed");}
static void launch(const uint16_t*w,const float*x,float*y,uint32_t rows,hipStream_t stream){require(lie_hip_qwen_small_gemm(w,1,x,y,rows,320,10240,stream),"Small binding refused");check(hipGetLastError());}
int main(int argc,char**argv){
 if(argc==2&&std::strcmp(argv[1],"--build-info")==0){std::puts("{\"synthetic\":true,\"target\":\"gfx1151\",\"model_inference\":false,\"operator\":\"hc-down8-packed\"}");return 0;}
 const bool timings=argc==2&&std::strcmp(argv[1],"--timings")==0;
 if(!(argc==2&&(timings||std::strcmp(argv[1],"--qualify")==0)))return 2;
 Owned owned;unsigned cases=0,failed=0;bool complete=false,detector=false;
 std::vector<float> measured_control,measured_candidate;
 try{
  owned.buffers.reserve(4);owned.graphs.reserve(2);owned.execs.reserve(2);owned.events.reserve(2);
  hipDeviceProp_t device{};check(hipGetDeviceProperties(&device,0));require(std::strncmp(device.gcnArchName,"gfx1151",7)==0&&device.warpSize==32,"Unexpected GPU target");
  constexpr size_t W=320*10240,X=9*10240,O=9*320,G=16;
  auto*w=owned.take<uint16_t>(W+32);auto*x=owned.take<float>(X+32);auto*a=owned.take<float>(O+32);auto*b=owned.take<float>(O+32);
  std::vector<uint16_t> weights(W+32);std::vector<float> input(X+32),empty(O+32,-83.125f);
  for(unsigned pattern=0;pattern<8;++pattern){
   uint32_t seed=0x132493a7u+pattern;
   for(size_t i=0;i<weights.size();++i){uint32_t q=rng(seed);
    weights[i]=pattern==0?0:pattern==4?uint16_t((q&0x8000u)|(1+(q&1023u))):uint16_t((q&0x8000u)|((8+(q%16))<<10)|(q&1023u));}
   for(size_t i=0;i<input.size();++i){uint32_t q=rng(seed);
    input[i]=std::bit_cast<float>((q&0x80000000u)|((115+(q%24))<<23)|(q&0x7fffffu));
    if(pattern==1)input[i]=float(int(i%127)-63)*0.125f;
    if(pattern==2&&i%17)input[i]=0;
    if(pattern==3)input[i]=(i%2?-1.0f:1.0f)*32768.0f;
    if(pattern==6)input[i]=float(int(i%19)-9)*0.0009765625f;
   }
   const unsigned align_cases=4;
   for(unsigned alignment=0;alignment<align_cases;++alignment){
    const size_t wo=G+(alignment==1||alignment==3),xo=G+(alignment==2||alignment==3);
    put(w,weights);put(x,input);put(a,empty);put(b,empty);
    mode(false);launch(w+wo,x+xo,a+G,8,nullptr);check(hipDeviceSynchronize());
    mode(true);launch(w+wo,x+xo,b+G,8,nullptr);check(hipDeviceSynchronize());
    auto control=get(a,empty.size()),candidate=get(b,empty.size());const auto different=diff(control,candidate);
    uint64_t nonfinite=0;bool guards=true;
    for(size_t i=0;i<control.size();++i){if(i<G||i>=G+8*320)guards&=control[i]==empty[i]&&candidate[i]==empty[i];else nonfinite+=!std::isfinite(control[i])||!std::isfinite(candidate[i]);}
    const bool unchanged=get(w,weights.size())==weights&&diff(get(x,input.size()),input)==0;
    if(!detector){auto wrong=control;wrong[G]=std::bit_cast<float>(std::bit_cast<uint32_t>(wrong[G])^1u);detector=diff(wrong,candidate)!=0;}
    ++cases;failed+=different||nonfinite||!guards||!unchanged;
    std::printf("{\"operation\":\"hc-down8\",\"pattern\":%u,\"alignment\":%u,\"rows\":8,\"different_bits\":%llu,\"nonfinite\":%llu,\"guards_intact\":%s,\"inputs_unchanged\":%s}\n",pattern,alignment,(unsigned long long)different,(unsigned long long)nonfinite,guards?"true":"false",unchanged?"true":"false");
   }
  }
  for(uint32_t rows:{1u,2u,7u,9u}){
   put(a,empty);put(b,empty);mode(false);launch(w+G,x+G,a+G,rows,nullptr);check(hipDeviceSynchronize());
   mode(true);launch(w+G,x+G,b+G,rows,nullptr);check(hipDeviceSynchronize());
   auto control=get(a,empty.size()),candidate=get(b,empty.size());auto different=diff(control,candidate);bool guards=true;uint64_t nonfinite=0;
   for(size_t i=0;i<control.size();++i){if(i<G||i>=G+rows*320)guards&=control[i]==empty[i]&&candidate[i]==empty[i];else nonfinite+=!std::isfinite(control[i])||!std::isfinite(candidate[i]);}
   const bool unchanged=get(w,weights.size())==weights&&diff(get(x,input.size()),input)==0;
   ++cases;failed+=different||nonfinite||!guards||!unchanged;
   std::printf("{\"operation\":\"hc-down8-fallback\",\"pattern\":7,\"alignment\":0,\"rows\":%u,\"different_bits\":%llu,\"nonfinite\":%llu,\"guards_intact\":%s,\"inputs_unchanged\":%s}\n",rows,(unsigned long long)different,(unsigned long long)nonfinite,guards?"true":"false",unchanged?"true":"false");
  }
  complete=true;
  if(timings&&failed==0&&detector){
   check(hipStreamCreateWithFlags(&owned.stream,hipStreamNonBlocking));
   for(unsigned variant=0;variant<2;++variant){
    mode(variant!=0);hipGraph_t graph=nullptr;check(hipStreamBeginCapture(owned.stream,hipStreamCaptureModeThreadLocal));
    for(unsigned j=0;j<100;++j)launch(w+G,x+G,a+G,8,owned.stream);
    check(hipStreamEndCapture(owned.stream,&graph));owned.graphs.push_back(graph);
    hipGraphExec_t exec=nullptr;check(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));owned.execs.push_back(exec);
   }
   for(unsigned v=0;v<2;++v)for(unsigned warm=0;warm<10;++warm)check(hipGraphLaunch(owned.execs[v],owned.stream));
   check(hipStreamSynchronize(owned.stream));
   hipEvent_t start=nullptr,stop=nullptr;check(hipEventCreate(&start));owned.events.push_back(start);check(hipEventCreate(&stop));owned.events.push_back(stop);
   for(unsigned v:{0u,1u,1u,0u}){
    check(hipEventRecord(start,owned.stream));check(hipGraphLaunch(owned.execs[v],owned.stream));check(hipEventRecord(stop,owned.stream));check(hipEventSynchronize(stop));
    float ms=0;check(hipEventElapsedTime(&ms,start,stop));require(ms>0,"Invalid event timing");(v?measured_candidate:measured_control).push_back(ms*1000/100);
    std::printf("{\"operation\":\"hc-down8-timing\",\"candidate\":%s,\"graph_launches\":1,\"kernels_per_graph\":100,\"microseconds_per_kernel\":%.9g}\n",v?"true":"false",ms*1000/100);
   }
  }
 }catch(const std::exception&e){std::fprintf(stderr,"Synthetic HC-down8 fixture: %s\n",e.what());}
 bool retired=owned.close();
 std::printf("{\"synthetic\":true,\"model_inference\":false,\"complete\":%s,\"cases\":%u,\"failed_cases\":%u,\"detector_verified\":%s,\"microtiming_requested\":%s,\"microtiming_complete\":%s,\"end_to_end_performance_assessed\":false,\"retired\":%s}\n",complete?"true":"false",cases,failed,detector?"true":"false",timings?"true":"false",measured_control.size()==2&&measured_candidate.size()==2?"true":"false",retired?"true":"false");
 return complete&&cases==36&&failed==0&&detector&&retired&&(!timings||(measured_control.size()==2&&measured_candidate.size()==2))?0:1;
}
