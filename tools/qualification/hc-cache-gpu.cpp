// SPDX-License-Identifier: MIT
// Fixed F16 weights/F32 inputs. No model or host model-forward operation.
#include "lie/hip_qwen_small.h"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>
static void check(hipError_t e) {if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
static void require(bool ok,const char* s) {if(!ok)throw std::runtime_error(s);}
static uint32_t rng(uint32_t& x) {x^=x<<13;x^=x>>17;x^=x<<5;return x;}
template<class T>static void put(T*d,const std::vector<T>&h) {check(hipMemcpy(d,h.data(),h.size()*sizeof(T),hipMemcpyHostToDevice));}
template<class T>static std::vector<T> get(const T*d,size_t n) {std::vector<T>h(n);check(hipMemcpy(h.data(),d,n*sizeof(T),hipMemcpyDeviceToHost));return h;}
static uint64_t different(const std::vector<float>&a,const std::vector<float>&b) {
 require(a.size()==b.size(),"Comparison length mismatch");uint64_t n=0;
 for(size_t i=0;i<a.size();++i)n+=std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i]);
 return n;
}
struct Owned {
 std::vector<void*> buffers;hipStream_t stream=nullptr;hipGraph_t graph=nullptr;hipGraphExec_t exec=nullptr;
 template<class T>T* take(size_t n) {void*p=nullptr;check(hipMalloc(&p,n*sizeof(T)));buffers.push_back(p);return static_cast<T*>(p);}
 void clear_graph() {if(exec){check(hipGraphExecDestroy(exec));exec=nullptr;}if(graph){check(hipGraphDestroy(graph));graph=nullptr;}}
 bool close() {
  bool ok=hipDeviceSynchronize()==hipSuccess;
  if(exec&&hipGraphExecDestroy(exec)!=hipSuccess)ok=false;
  if(graph&&hipGraphDestroy(graph)!=hipSuccess)ok=false;
  if(stream&&hipStreamDestroy(stream)!=hipSuccess)ok=false;
  for(void*p:buffers)if(hipFree(p)!=hipSuccess)ok=false;
  return ok;
 }
};
int main(int argc,char**argv) {
 if(argc==2&&!std::strcmp(argv[1],"--build-info")) {
  std::puts("{\"synthetic\":true,\"target\":\"gfx1151\",\"operator\":\"hc-cache-packed-v2\",\"model_inference\":false}");return 0;
 }
 if(argc!=2||std::strcmp(argv[1],"--qualify"))return 2;
 Owned o;unsigned cases=0,reports=0,failures=0;bool complete=false,detector=false;
 try {
  o.buffers.reserve(4);hipDeviceProp_t device{};check(hipGetDeviceProperties(&device,0));
  require(!std::strncmp(device.gcnArchName,"gfx1151",7)&&device.warpSize==32,"Unexpected GPU target");
  check(hipStreamCreateWithFlags(&o.stream,hipStreamNonBlocking));
  constexpr size_t W=320*10240,B=2048*10240,G=16;
  auto*w=o.take<uint16_t>(W+32);auto*x=o.take<float>(B+32);
  auto*a=o.take<float>(B+32);auto*b=o.take<float>(B+32);
  const auto launch=[&](bool packed,uint32_t rows,uint32_t m,uint32_t k,size_t wo,size_t xo) {
   auto fn=packed?lie_hip_qwen_small_gemm_rows_hc_packed:lie_hip_qwen_small_gemm_rows;
   require(fn(w+wo,1,x+xo,packed?b+G:a+G,rows,m,k,o.stream),"HC cache binding refused");
   check(hipGetLastError());
  };
  for(unsigned pattern=0;pattern<4;++pattern) {
   uint32_t seed=0x1324ab98u+pattern;
   std::vector<uint16_t> weights(W+32);
   for(auto&v:weights) {auto q=rng(seed);v=pattern==0?0:pattern==3?uint16_t((q&0x8000u)|(1+q%1023)):uint16_t((q&0x8000u)|((8+q%16)<<10)|(q&1023));}
   put(w,weights);
   for(unsigned direction=0;direction<2;++direction) {
    const uint32_t m=direction?10240:320,k=direction?320:10240;
    std::vector<float> input(2048*k+32);
    for(size_t i=0;i<input.size();++i) {
     auto q=rng(seed);input[i]=std::bit_cast<float>((q&0x80000000u)|((115+q%24)<<23)|(q&0x7fffff));
     if(pattern==2)input[i]=i%17?0.0f:float(int(i%127)-63)*0.125f;
    }
    put(x,input);
    // Grouped MTP verification may append any tail of 1–7 positions.
    for(uint32_t rows:{1u,7u,8u,9u,10u,11u,12u,13u,14u,15u,16u,17u,31u,32u,33u,2047u,2048u}) {
     // Four misalignment combinations exercise refusal/fallback at the
     // grouped boundary and the real prompt-tail width.
     const unsigned alignments=pattern==1&&(rows==8||rows==2047)?4:1;
     for(unsigned alignment=0;alignment<alignments;++alignment) {
      const size_t wo=G+((alignment&1)?1:0),xo=G+((alignment&2)?1:0);
      std::vector<float> blank(size_t(rows)*m+2*G,-83.125f);
      // Matching omitted writes must fail even when both kernels skip the same tail.
      std::fill(blank.begin()+G,blank.end()-G,std::numeric_limits<float>::quiet_NaN());
      put(a,blank);put(b,blank);
      launch(false,rows,m,k,wo,xo);launch(true,rows,m,k,wo,xo);check(hipStreamSynchronize(o.stream));
      auto control=get(a,blank.size());
      auto compare=[&](unsigned replay) {
       auto candidate=get(b,blank.size());auto bits=different(control,candidate);uint64_t nonfinite=0;bool guards=true;
       for(size_t i=0;i<control.size();++i) {
        if(i<G||i>=G+size_t(rows)*m)guards&=control[i]==blank[i]&&candidate[i]==blank[i];
        else nonfinite+=!std::isfinite(control[i])||!std::isfinite(candidate[i]);
       }
       if(!detector) {auto wrong=control;wrong[G]=std::bit_cast<float>(std::bit_cast<uint32_t>(wrong[G])^1u);detector=different(wrong,control)==1;}
       ++reports;failures+=bits||nonfinite||!guards;
       std::printf("{\"operation\":\"hc-cache-packed\",\"pattern\":%u,\"m\":%u,\"k\":%u,\"rows\":%u,\"alignment\":%u,\"replay\":%u,\"different_bits\":%llu,\"nonfinite\":%llu,\"guards_intact\":%s}\n",pattern,m,k,rows,alignment,replay,(unsigned long long)bits,(unsigned long long)nonfinite,guards?"true":"false");
      };
      ++cases;compare(0);
      if(pattern==1&&alignment==0&&((rows>=8&&rows<=16)||rows==2047||rows==2048)) {
       check(hipStreamBeginCapture(o.stream,hipStreamCaptureModeThreadLocal));launch(true,rows,m,k,wo,xo);
       check(hipStreamEndCapture(o.stream,&o.graph));check(hipGraphInstantiate(&o.exec,o.graph,nullptr,nullptr,0));
       for(unsigned replay=1;replay<=2;++replay) {put(b,blank);check(hipGraphLaunch(o.exec,o.stream));check(hipStreamSynchronize(o.stream));compare(replay);}
       o.clear_graph();
      }
     }
    }
    require(different(get(x,input.size()),input)==0,"Input mutated");
   }
   require(get(w,weights.size())==weights,"Weights mutated");
  }
  complete=true;
 }catch(const std::exception&e) {std::fprintf(stderr,"Synthetic HC cache fixture: %s\n",e.what());}
 bool retired=o.close();
 std::printf("{\"synthetic\":true,\"model_inference\":false,\"complete\":%s,\"cases\":%u,\"reports\":%u,\"failures\":%u,\"detector_verified\":%s,\"retired\":%s,\"performance_assessed\":false}\n",complete?"true":"false",cases,reports,failures,detector?"true":"false",retired?"true":"false");
 return complete&&cases==148&&reports==192&&!failures&&detector&&retired?0:1;
}
