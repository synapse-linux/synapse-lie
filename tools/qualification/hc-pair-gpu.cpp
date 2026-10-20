// SPDX-License-Identifier: MIT
// Synthetic fixed operands only; retained scalar kernels and independent FP64
// spot products. Model/state correctness and end-to-end speed are separate gates.
#include "lie/hip_qwen_hc_pair.h"
#include "lie/hip_qwen_small.h"
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
extern "C" void reference_up(const void*,const float*,const float*,const float*,
                             float*,float*,float*,unsigned,void*);
static void check(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
static void require(bool b,const char*s){if(!b)throw std::runtime_error(s);}
struct Owned {
 std::vector<void*> buffers;hipStream_t stream=nullptr;
 std::vector<hipGraph_t> graphs;std::vector<hipGraphExec_t> execs;std::vector<hipEvent_t> events;
 template<class T>T*take(size_t n){void*p=nullptr;check(hipMalloc(&p,n*sizeof(T)));buffers.push_back(p);return static_cast<T*>(p);}
 bool close(){bool ok=hipDeviceSynchronize()==hipSuccess;
  for(auto e:events)if(hipEventDestroy(e)!=hipSuccess)ok=false;
  for(auto e:execs)if(hipGraphExecDestroy(e)!=hipSuccess)ok=false;
  for(auto g:graphs)if(hipGraphDestroy(g)!=hipSuccess)ok=false;
  if(stream&&hipStreamDestroy(stream)!=hipSuccess)ok=false;
  for(void*p:buffers)if(hipFree(p)!=hipSuccess)ok=false;
  return ok;}
};
static uint32_t rng(uint32_t&x){x^=x<<13;x^=x>>17;x^=x<<5;return x;}
template<class T>static void put(T*d,const std::vector<T>&v){check(hipMemcpy(d,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));}
template<class T>static std::vector<T>get(T*d,size_t n){std::vector<T>v(n);check(hipMemcpy(v.data(),d,n*sizeof(T),hipMemcpyDeviceToHost));return v;}
static uint64_t diff(const std::vector<float>&a,const std::vector<float>&b){require(a.size()==b.size(),"Span mismatch");uint64_t n=0;for(size_t i=0;i<a.size();++i)n+=std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i]);return n;}
static void retain(std::FILE*f,unsigned pattern,unsigned rows,unsigned operation,unsigned slot,
 const std::vector<float>&a,const std::vector<float>&b){
 require(f&&a.size()==b.size()&&a.size()<=UINT32_MAX,"Invalid retained array");
 const uint32_t header[5]={pattern,rows,operation,slot,static_cast<uint32_t>(a.size())};
 require(std::fwrite(header,sizeof(header),1,f)==1&&
         std::fwrite(a.data(),sizeof(float),a.size(),f)==a.size()&&
         std::fwrite(b.data(),sizeof(float),b.size(),f)==b.size(),"Cannot retain full outputs");
}
static double half(uint16_t h){const unsigned e=(h>>10)&31,f=h&1023;double v=e?std::ldexp(1.0+f/1024.0,int(e)-15):std::ldexp(double(f),-24);return h&0x8000?-v:v;}
static uint64_t fp64(const std::vector<uint16_t>&w,const std::vector<float>&x,
 const std::vector<float>&y,unsigned rows,unsigned k,unsigned m,size_t guard,
 double&maximum){uint64_t bad=0;
 for(unsigned t=0;t<rows;++t)for(unsigned r:{0u,1u,m/2,m-1}){
  double sum=0,abs=0;
  for(unsigned i=0;i<k;++i){double p=half(w[guard+size_t(r)*k+i])*x[guard+size_t(t)*k+i];sum+=p;abs+=std::abs(p);}
  double error=std::abs(double(y[guard+size_t(t)*m+r])-sum);maximum=std::max(maximum,error);
  bad+=!std::isfinite(error)||error>abs*8e-6+1e-10;
 }return bad;}
static void down(bool candidate,const uint16_t*w,const float*x,float*y,unsigned rows,void*s){
 if(candidate)require(lie_hip_qwen_hc_pair_down(w,x,y,rows,s),"Pair down refused");
 else for(unsigned t=0;t<rows;++t)require(lie_hip_qwen_small_gemm(w,1,x+t*10240,y+t*320,1,320,10240,s),"Reference down refused");
 check(hipGetLastError());}
static void up(bool candidate,const uint16_t*w,const float*lo,const float*xn,const float*iw,
 float*y,float*inject,float*gates,unsigned rows,void*s){
 if(candidate)require(lie_hip_qwen_hc_pair_up_mix(w,lo,xn,iw,y,inject,gates,rows,s),"Pair up refused");
 else reference_up(w,lo,xn,iw,y,inject,gates,rows,s);
 check(hipGetLastError());}
int main(int argc,char**argv){
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::puts("{\"synthetic\":true,\"target\":\"gfx1151\",\"operator\":\"hc-short-pair\",\"model_inference\":false}");return 0;}
 const bool timing=argc==3&&!std::strcmp(argv[1],"--timings");
 if(!(argc==3&&(timing||!std::strcmp(argv[1],"--qualify"))))return 2;
 std::FILE*arrays=std::fopen(argv[2],"wbx");if(!arrays)return 2;
 Owned own;unsigned cases=0,failed=0,refusals=0,timing_records=0;bool complete=false,detector=false;
 try{
  own.buffers.reserve(12);own.graphs.reserve(28);own.execs.reserve(28);own.events.reserve(2);
  hipDeviceProp_t prop{};check(hipGetDeviceProperties(&prop,0));
  require(!std::strncmp(prop.gcnArchName,"gfx1151",7)&&prop.warpSize==32,"Unexpected architecture");
  constexpr size_t G=16,W=320*10240,X=8*10240,Lo=8*320,Y=8*2560,IW=4*10240,I=8*40;
  auto*dw=own.take<uint16_t>(W+2*G);auto*uw=own.take<uint16_t>(W+2*G);
  auto*x=own.take<float>(X+2*G);auto*lo=own.take<float>(Lo+2*G);auto*iw=own.take<float>(IW+2*G);
  auto*a=own.take<float>(X+2*G);auto*b=own.take<float>(X+2*G);
  auto*ga=own.take<float>(X+2*G);auto*gb=own.take<float>(X+2*G);
  auto*ia=own.take<float>(I+2*G);auto*ib=own.take<float>(I+2*G);
  std::vector<uint16_t> wd(W+2*G),wu(W+2*G);
  std::vector<float> hx(X+2*G),hl(Lo+2*G),hiw(IW+2*G);
  std::vector<float> blank(X+2*G,-83.125f),iblank(I+2*G,-83.125f);
  for(unsigned pattern=0;pattern<12;++pattern){
   uint32_t seed=0x54671481u+pattern;
   for(auto*weights:{&wd,&wu})for(auto&v:*weights){unsigned q=rng(seed);
    v=uint16_t((q&0x8000)|((8+q%16)<<10)|(q&1023));
    if(pattern==0)v=0;
    if(pattern==4)v=uint16_t((q&0x8000)|(1+(q&1023)));
    if(pattern==8)v=uint16_t((q&0x8000)|0x3c00);
   }
   for(auto*input:{&hx,&hl,&hiw})for(size_t i=0;i<input->size();++i){unsigned q=rng(seed);
    float v=std::bit_cast<float>((q&0x80000000)|((115+q%24)<<23)|(q&0x7fffff));
    if(pattern==1)v=float(int(i%127)-63)*0.125f;
    if(pattern==2&&i%17)v=0;
    if(pattern==3)v=(i%2?-1.0f:1.0f)*32768;
    if(pattern==5)v=std::bit_cast<float>((q&0x80000000)|(1+q%0x7fffff));
    if(pattern==6)v=float(int(i%19)-9)*0.0009765625f;
    if(pattern==7)v=std::copysign(0.0f,v);
    if(pattern==9)v=(i%2?-1.0f:1.0f)*1e15f;
    if(pattern==10)v=i%5?1.0f:1e-6f;
    (*input)[i]=v;
   }
   put(dw,wd);put(uw,wu);put(x,hx);put(lo,hl);put(iw,hiw);
   for(unsigned rows:{2u,3u,4u,5u,6u,7u,8u}){
    put(a,blank);put(b,blank);down(false,dw+G,x+G,a+G,rows,nullptr);
    down(true,dw+G,x+G,b+G,rows,nullptr);check(hipDeviceSynchronize());
    auto av=get(a,blank.size()),bv=get(b,blank.size());auto different=diff(av,bv);
    retain(arrays,pattern,rows,0,0,av,bv);
    bool guards=true;uint64_t finite=0;for(size_t i=0;i<av.size();++i)
     if(i<G||i>=G+rows*320)guards&=av[i]==blank[i]&&bv[i]==blank[i];else finite+=!std::isfinite(av[i])||!std::isfinite(bv[i]);
    double max_error=0;auto oracle=fp64(wd,hx,bv,rows,10240,320,G,max_error);
    ++cases;failed+=different||!guards||finite||oracle;
    if(!detector){auto corrupted=bv;corrupted[G]=std::bit_cast<float>(std::bit_cast<uint32_t>(corrupted[G])^1u);detector=diff(av,corrupted)!=different;}
    std::printf("{\"op\":\"down\",\"pattern\":%u,\"rows\":%u,\"different_bits\":%llu,\"guards\":%s,\"nonfinite\":%llu,\"fp64_failed\":%llu,\"fp64_max_abs\":%.9g}\n",pattern,rows,(unsigned long long)different,guards?"true":"false",(unsigned long long)finite,(unsigned long long)oracle,max_error);
    for(bool injection:{false,true})for(bool witness:{false,true}){
     put(a,blank);put(b,blank);put(ga,blank);put(gb,blank);put(ia,iblank);put(ib,iblank);
     up(false,uw+G,lo+G,x+G,injection?iw+G:nullptr,a+G,ia+G,witness?ga+G:nullptr,rows,nullptr);
     up(true,uw+G,lo+G,x+G,injection?iw+G:nullptr,b+G,ib+G,witness?gb+G:nullptr,rows,nullptr);
     check(hipDeviceSynchronize());auto av=get(a,blank.size()),bv=get(b,blank.size());
     auto gav=get(ga,blank.size()),gbv=get(gb,blank.size());auto iav=get(ia,iblank.size()),ibv=get(ib,iblank.size());
     const unsigned operation=1+2*unsigned(injection)+unsigned(witness);
     retain(arrays,pattern,rows,operation,0,av,bv);
     retain(arrays,pattern,rows,operation,1,gav,gbv);
     retain(arrays,pattern,rows,operation,2,iav,ibv);
     auto different=diff(av,bv)+diff(gav,gbv)+diff(iav,ibv);bool guards=true;uint64_t finite=0;
     for(size_t i=0;i<av.size();++i){if(i<G||i>=G+rows*2560)guards&=av[i]==blank[i]&&bv[i]==blank[i];else finite+=!std::isfinite(av[i])||!std::isfinite(bv[i]);
      if(!witness||i<G||i>=G+rows*10240)guards&=gav[i]==blank[i]&&gbv[i]==blank[i];else finite+=!std::isfinite(gav[i])||!std::isfinite(gbv[i]);}
     for(size_t i=0;i<iav.size();++i)if(!injection||i<G||i>=G+rows*40)guards&=iav[i]==iblank[i]&&ibv[i]==iblank[i];else finite+=!std::isfinite(iav[i])||!std::isfinite(ibv[i]);
     double max_error=0;auto oracle=witness?fp64(wu,hl,gbv,rows,320,10240,G,max_error):0;
     ++cases;failed+=different||!guards||finite||oracle;
     std::printf("{\"op\":\"up-mix\",\"pattern\":%u,\"rows\":%u,\"injection\":%s,\"witness\":%s,\"different_bits\":%llu,\"guards\":%s,\"nonfinite\":%llu,\"fp64_failed\":%llu,\"fp64_max_abs\":%.9g}\n",pattern,rows,injection?"true":"false",witness?"true":"false",(unsigned long long)different,guards?"true":"false",(unsigned long long)finite,(unsigned long long)oracle,max_error);
    }
   }
   require(get(dw,wd.size())==wd&&get(uw,wu.size())==wu&&diff(get(x,hx.size()),hx)==0&&diff(get(lo,hl.size()),hl)==0&&diff(get(iw,hiw.size()),hiw)==0,"Input mutated");
  }
  for(unsigned rows:{0u,1u,9u,16u}){require(!lie_hip_qwen_hc_pair_down(dw+G,x+G,a+G,rows,nullptr),"Invalid down admitted");
   require(!lie_hip_qwen_hc_pair_up_mix(uw+G,lo+G,x+G,iw+G,a+G,ia+G,nullptr,rows,nullptr),"Invalid up admitted");refusals+=2;}
  require(!lie_hip_qwen_hc_pair_down(dw+G+1,x+G,a+G,2,nullptr),"Unaligned weights admitted");++refusals;
  require(!lie_hip_qwen_hc_pair_down(dw+G,x+G+1,a+G,2,nullptr),"Unaligned input admitted");++refusals;
  require(!lie_hip_qwen_hc_pair_down(nullptr,x+G,a+G,2,nullptr),"Null weights admitted");++refusals;
  require(!lie_hip_qwen_hc_pair_up_mix(uw+G,lo+G+1,x+G,iw+G,a+G,ia+G,nullptr,2,nullptr),"Unaligned low admitted");++refusals;
  require(!lie_hip_qwen_hc_pair_up_mix(uw+G,lo+G,x+G,iw+G,a+G,nullptr,nullptr,2,nullptr),"Missing injection output admitted");++refusals;
  complete=true;
  if(timing&&failed==0&&detector){
   check(hipStreamCreateWithFlags(&own.stream,hipStreamNonBlocking));
   for(unsigned rows:{2u,3u,4u,5u,6u,7u,8u})for(bool is_up:{false,true})for(bool candidate:{false,true}){
    hipGraph_t graph=nullptr;check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));
    for(unsigned j=0;j<100;++j)if(is_up)up(candidate,uw+G,lo+G,x+G,iw+G,a+G,ia+G,nullptr,rows,own.stream);else down(candidate,dw+G,x+G,a+G,rows,own.stream);
    check(hipStreamEndCapture(own.stream,&graph));own.graphs.push_back(graph);
    hipGraphExec_t exec=nullptr;check(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));own.execs.push_back(exec);
   }
   // Qualify captured/replayed execution before using its event timings.
   for(unsigned rows:{2u,3u,4u,5u,6u,7u,8u})for(unsigned op:{0u,1u}){
    const unsigned index=(rows-2)*4+op*2;
    put(a,blank);put(ia,iblank);check(hipGraphLaunch(own.execs[index],own.stream));
    check(hipStreamSynchronize(own.stream));auto reference=get(a,blank.size()),reference_inject=get(ia,iblank.size());
    put(a,blank);put(ia,iblank);check(hipGraphLaunch(own.execs[index+1],own.stream));
    check(hipStreamSynchronize(own.stream));auto candidate=get(a,blank.size()),candidate_inject=get(ia,iblank.size());
    retain(arrays,12,rows,op,0,reference,candidate);retain(arrays,12,rows,op,1,reference_inject,candidate_inject);
    const auto different=diff(reference,candidate)+diff(reference_inject,candidate_inject);
    std::printf("{\"op\":\"graph-parity\",\"rows\":%u,\"up_mix\":%s,\"different_bits\":%llu}\n",rows,op?"true":"false",(unsigned long long)different);
    require(different==0,"Graph replay parity failed");
   }
   for(auto exec:own.execs)for(unsigned warm=0;warm<3;++warm)check(hipGraphLaunch(exec,own.stream));
   check(hipStreamSynchronize(own.stream));hipEvent_t start=nullptr,stop=nullptr;check(hipEventCreate(&start));own.events.push_back(start);check(hipEventCreate(&stop));own.events.push_back(stop);
   for(unsigned rows:{2u,3u,4u,5u,6u,7u,8u})for(unsigned op:{0u,1u})for(unsigned v:{0u,1u,1u,0u}){
    unsigned index=(rows-2)*4+op*2+v;check(hipEventRecord(start,own.stream));check(hipGraphLaunch(own.execs[index],own.stream));check(hipEventRecord(stop,own.stream));check(hipEventSynchronize(stop));float ms=0;check(hipEventElapsedTime(&ms,start,stop));require(ms>0,"Invalid timing");
    ++timing_records;std::printf("{\"op\":\"%s-timing\",\"rows\":%u,\"candidate\":%s,\"microseconds_per_operator\":%.9g,\"operators_per_graph\":100}\n",op?"up-mix":"down",rows,v?"true":"false",ms*10);
   }
  }
 }catch(const std::exception&e){std::fprintf(stderr,"HC pair qualification: %s\n",e.what());}
 const bool arrays_saved=std::fclose(arrays)==0;
 const bool retired=own.close();
 std::printf("{\"synthetic\":true,\"model_inference\":false,\"complete\":%s,\"cases\":%u,\"failed_cases\":%u,\"detector_verified\":%s,\"refusals\":%u,\"timing_requested\":%s,\"timing_records\":%u,\"retired\":%s}\n",complete?"true":"false",cases,failed,detector?"true":"false",refusals,timing?"true":"false",timing_records,retired?"true":"false");
 return arrays_saved&&complete&&cases==420&&failed==0&&detector&&refusals==13&&retired&&(!timing||timing_records==56)?0:1;
}
