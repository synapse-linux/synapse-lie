// SPDX-License-Identifier: MIT
// Original encoded Q8_0 weights/Q8_1 activations, fixed operands only.
// Compare retained MMVQ against block-grouped waves; no model inference.
#include "lie/hip_qwen_q8_short.h"
#include "lie/hip_qwen_vector.h"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
static void check(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
static void require(bool b,const char*s){if(!b)throw std::runtime_error(s);}
struct Weight {uint16_t d;int8_t q[32];};
struct alignas(4) Input {uint16_t ds[2];int8_t q[32];};
static_assert(sizeof(Weight)==34&&sizeof(Input)==36);
struct Owned {
 std::vector<void*>buffers;hipStream_t stream=nullptr;
 std::vector<hipGraph_t>graphs;std::vector<hipGraphExec_t>execs;std::vector<hipEvent_t>events;
 template<class T>T*take(size_t n){void*p=nullptr;check(hipMalloc(&p,n*sizeof(T)));buffers.push_back(p);return static_cast<T*>(p);}
 bool close(){bool ok=hipDeviceSynchronize()==hipSuccess;
  for(auto e:events)if(hipEventDestroy(e)!=hipSuccess)ok=false;
  for(auto e:execs)if(hipGraphExecDestroy(e)!=hipSuccess)ok=false;
  for(auto g:graphs)if(hipGraphDestroy(g)!=hipSuccess)ok=false;
  if(stream&&hipStreamDestroy(stream)!=hipSuccess)ok=false;
  for(auto p:buffers)if(hipFree(p)!=hipSuccess)ok=false;return ok;}
};
static uint32_t rng(uint32_t&x){x^=x<<13;x^=x>>17;x^=x<<5;return x;}
static double half(uint16_t h){const unsigned e=(h>>10)&31,f=h&1023;double v=e?std::ldexp(1.0+f/1024.0,int(e)-15):std::ldexp(double(f),-24);return h&0x8000?-v:v;}
template<class T>static void put(T*d,const std::vector<T>&v){check(hipMemcpy(d,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));}
template<class T>static std::vector<T>get(const T*d,size_t n){std::vector<T>v(n);check(hipMemcpy(v.data(),d,n*sizeof(T),hipMemcpyDeviceToHost));return v;}
template<class T>static bool unchanged(const T*d,const std::vector<T>&v){auto x=get(d,v.size());return std::memcmp(x.data(),v.data(),v.size()*sizeof(T))==0;}
static uint64_t diff(const std::vector<float>&a,const std::vector<float>&b){require(a.size()==b.size(),"Span mismatch");uint64_t n=0;for(size_t i=0;i<a.size();++i)n+=std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i]);return n;}
static uint64_t oracle(const std::vector<Weight>&w,const std::vector<Input>&x,const std::vector<float>&out,unsigned n,unsigned m,unsigned k,size_t g,double&maximum){uint64_t bad=0;const unsigned stride=(k+511)/512*16;
 for(unsigned t=0;t<n;++t)for(unsigned r:{0u,1u<m?1u:0u,m/2,m-1}){
  double sum=0,abs=0;
  for(unsigned b=0;b<k/32;++b){const auto&a=w[g+size_t(r)*(k/32)+b];const auto&v=x[g+t*stride+b];double scale=half(a.d)*half(v.ds[0]);
   for(unsigned j=0;j<32;++j){double p=scale*int(a.q[j])*int(v.q[j]);sum+=p;abs+=std::abs(p);}}
  double error=std::abs(double(out[g+t*m+r])-sum);maximum=std::max(maximum,error);bad+=!std::isfinite(error)||error>abs*1e-5+1e-9;
 }return bad;}
static void launch(unsigned waves,const Weight*w,const Input*x,float*y,unsigned m,unsigned n,unsigned k,void*s){
 if(waves==1)require(lie_hip_qwen_q8_vector(w,nullptr,x,y,m,n,k,s)==0,"Retained vector refused");
 else{require(lie_hip_qwen_q8_short(w,x,y,m,n,k,waves,s),"Short-row binding refused");check(hipGetLastError());}}
int main(int argc,char**argv){
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::puts("{\"synthetic\":true,\"target\":\"gfx1151\",\"operator\":\"Q8_0-Q8_1-short-rows\",\"model_inference\":false}");return 0;}
 bool timing=argc==2&&!std::strcmp(argv[1],"--timings");if(!(argc==2&&(timing||!std::strcmp(argv[1],"--qualify"))))return 2;
 constexpr size_t G=16;constexpr unsigned MaxM=248320,MaxK=6144;
 // Largest reached weight matrix is vocabulary K2560/M248320, not MaxM*MaxK.
 constexpr size_t MaxW=size_t(MaxM)*(2560/32),MaxX=3*((MaxK+511)/512*16),MaxY=3*MaxM;
 const std::array<std::array<unsigned,2>,5>shapes{{{16384,2560},{2560,6144},{13312,2560},{248320,2560},{2560,640}}};
 Owned own;unsigned cases=0,failed=0,refusals=0,timing_records=0;bool complete=false,detector=false;
 try{
  own.buffers.reserve(4);own.graphs.reserve(8);own.execs.reserve(8);own.events.reserve(2);
  hipDeviceProp_t device{};check(hipGetDeviceProperties(&device,0));require(!std::strncmp(device.gcnArchName,"gfx1151",7)&&device.warpSize==32,"Unexpected GPU target");
  auto*w=own.take<Weight>(MaxW+2*G);auto*x=own.take<Input>(MaxX+2*G);auto*a=own.take<float>(MaxY+2*G);auto*b=own.take<float>(MaxY+2*G);
  std::vector<Weight>hw;std::vector<Input>hx;std::vector<float>blank;
  auto prepare=[&](unsigned pattern,unsigned m,unsigned k){
   hw.resize(size_t(m)*(k/32)+2*G);hx.resize(3*((k+511)/512*16)+2*G);blank.assign(3*size_t(m)+2*G,-83.125f);uint32_t seed=0x44671238u+pattern;
   for(auto&v:hw){unsigned q=rng(seed);v.d=uint16_t(((8+q%12)<<10)|(q&1023));if(pattern==3)v.d=uint16_t(1+q%1023);
    for(unsigned j=0;j<32;++j){v.q[j]=int8_t(rng(seed)&255);if(pattern==1)v.q[j]=j%2?-128:127;if(pattern==2&&j%5)v.q[j]=0;}}
   for(auto&v:hx){unsigned q=rng(seed);v.ds[0]=uint16_t(((8+q%12)<<10)|(q&1023));v.ds[1]=0;if(pattern==3)v.ds[0]=uint16_t(1+q%1023);
    for(unsigned j=0;j<32;++j){v.q[j]=int8_t(rng(seed)&255);if(pattern==1)v.q[j]=j%2?127:-128;if(pattern==2)v.q[j]=j%2?127:-127;}}
   put(w,hw);put(x,hx);
  };
  auto verify=[&](unsigned pattern,unsigned m,unsigned k,unsigned n,unsigned waves,bool tail){
   put(a,blank);put(b,blank);launch(1,w+G,x+G,a+G,m,n,k,nullptr);launch(waves,w+G,x+G,b+G,m,n,k,nullptr);check(hipDeviceSynchronize());
   auto av=get(a,blank.size()),bv=get(b,blank.size());const auto different=diff(av,bv);bool guards=true;uint64_t nonfinite=0;
   for(size_t i=0;i<av.size();++i)if(i<G||i>=G+size_t(n)*m)guards&=av[i]==blank[i]&&bv[i]==blank[i];else nonfinite+=!std::isfinite(av[i])||!std::isfinite(bv[i]);
   double max_error=0;const auto fp64_bad=oracle(hw,hx,bv,n,m,k,G,max_error);const bool immutable=unchanged(w,hw)&&unchanged(x,hx);
   if(!detector){auto wrong=bv;wrong[G]=std::bit_cast<float>(std::bit_cast<uint32_t>(wrong[G])^1u);detector=diff(av,wrong)!=different;}
   ++cases;failed+=different||!guards||nonfinite||fp64_bad||!immutable;
   std::printf("{\"op\":\"q8-short\",\"pattern\":%u,\"m\":%u,\"k\":%u,\"rows\":%u,\"waves\":%u,\"tail_case\":%s,\"different_bits\":%llu,\"guards\":%s,\"inputs_unchanged\":%s,\"nonfinite\":%llu,\"fp64_failed\":%llu,\"fp64_max_abs\":%.9g}\n",pattern,m,k,n,waves,tail?"true":"false",(unsigned long long)different,guards?"true":"false",immutable?"true":"false",(unsigned long long)nonfinite,(unsigned long long)fp64_bad,max_error);
  };
  for(unsigned pattern=0;pattern<4;++pattern)for(auto shape:shapes){unsigned m=shape[0],k=shape[1];prepare(pattern,m,k);for(unsigned n:{2u,3u})for(unsigned waves:{2u,4u,8u})verify(pattern,m,k,n,waves,false);}
  for(auto shape:std::array<std::array<unsigned,2>,4>{{{1,32},{17,512},{65,1056},{257,2560}}}){prepare(0,shape[0],shape[1]);for(unsigned n:{2u,3u})verify(0,shape[0],shape[1],n,4,true);}
  for(unsigned n:{0u,1u,4u,8u,2048u}){require(!lie_hip_qwen_q8_short(w+G,x+G,a+G,16384,n,2560,4,nullptr),"Invalid row count admitted");++refusals;}
  for(unsigned waves:{0u,1u,3u,16u}){require(!lie_hip_qwen_q8_short(w+G,x+G,a+G,16384,2,2560,waves,nullptr),"Invalid wave group admitted");++refusals;}
  require(!lie_hip_qwen_q8_short(w+G,x+G,a+G,320,2,10240,4,nullptr),"HC route admitted");++refusals;
  require(!lie_hip_qwen_q8_short(nullptr,x+G,a+G,16384,2,2560,4,nullptr),"Null weights admitted");++refusals;
  require(!lie_hip_qwen_q8_short(reinterpret_cast<char*>(w+G)+1,x+G,a+G,16384,2,2560,4,nullptr),"Unaligned weights admitted");++refusals;
  require(!lie_hip_qwen_q8_short(w+G,reinterpret_cast<char*>(x+G)+2,a+G,16384,2,2560,4,nullptr),"Unaligned input admitted");++refusals;
  require(!lie_hip_qwen_q8_short(w+G,x+G,nullptr,16384,2,2560,4,nullptr),"Null output admitted");++refusals;
  complete=true;
  if(timing&&failed==0&&detector){
   check(hipStreamCreateWithFlags(&own.stream,hipStreamNonBlocking));hipEvent_t start=nullptr,stop=nullptr;check(hipEventCreate(&start));own.events.push_back(start);check(hipEventCreate(&stop));own.events.push_back(stop);
   for(auto shape:shapes){unsigned m=shape[0],k=shape[1];prepare(0,m,k);
    for(unsigned n:{2u,3u}){
     for(unsigned waves:{1u,2u,4u,8u}){
      hipGraph_t graph=nullptr;check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));
      for(unsigned j=0;j<32;++j)launch(waves,w+G,x+G,a+G,m,n,k,own.stream);
      check(hipStreamEndCapture(own.stream,&graph));own.graphs.push_back(graph);hipGraphExec_t exec=nullptr;check(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));own.execs.push_back(exec);
     }
     const size_t base=own.execs.size()-4;
     for(unsigned v=0;v<4;++v)for(unsigned warm=0;warm<2;++warm)check(hipGraphLaunch(own.execs[base+v],own.stream));check(hipStreamSynchronize(own.stream));
     for(unsigned candidate:{1u,2u,3u})for(unsigned v:{0u,candidate,candidate,0u}){
      check(hipEventRecord(start,own.stream));check(hipGraphLaunch(own.execs[base+v],own.stream));check(hipEventRecord(stop,own.stream));check(hipEventSynchronize(stop));float ms=0;check(hipEventElapsedTime(&ms,start,stop));require(ms>0,"Invalid event timing");++timing_records;
      std::printf("{\"op\":\"q8-short-timing\",\"m\":%u,\"k\":%u,\"rows\":%u,\"comparison_waves\":%u,\"waves\":%u,\"microseconds_per_operator\":%.9g,\"operators_per_graph\":32}\n",m,k,n,1u<<candidate,1u<<v,ms*1000/32);
     }
     // Graphs retain only this fixture's borrowed buffers, which stay live.
    }
   }
  }
 }catch(const std::exception&e){std::fprintf(stderr,"Q8 short qualification: %s\n",e.what());}
 const bool retired=own.close();std::printf("{\"synthetic\":true,\"model_inference\":false,\"complete\":%s,\"cases\":%u,\"failed_cases\":%u,\"detector_verified\":%s,\"refusals\":%u,\"timing_requested\":%s,\"timing_records\":%u,\"retired\":%s}\n",complete?"true":"false",cases,failed,detector?"true":"false",refusals,timing?"true":"false",timing_records,retired?"true":"false");
 return complete&&cases==128&&failed==0&&detector&&refusals==14&&retired&&(!timing||timing_records==120)?0:1;
}
