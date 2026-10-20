// SPDX-License-Identifier: MIT
// Fixed F16 HC operands; exact parent comparison, not model inference.
#include "lie/hip_qwen_matrix.h"
#include <hip/hip_runtime_api.h>
#include <zlib.h>
#include <fcntl.h>
#include <unistd.h>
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
template<class T>static void put(T*d,const std::vector<T>&v){check(hipMemcpy(d,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));}
template<class T>static std::vector<T>get(const T*d,size_t n){std::vector<T>v(n);check(hipMemcpy(v.data(),d,n*sizeof(T),hipMemcpyDeviceToHost));return v;}
template<class T>static bool unchanged(const T*d,const std::vector<T>&v){auto x=get(d,v.size());return !std::memcmp(x.data(),v.data(),v.size()*sizeof(T));}
static void bytes(gzFile f,const void*p,size_t n){require(gzwrite(f,p,unsigned(n))==int(n),"Archive write failed");}
static constexpr unsigned G=16,K=10240,M=320,MaxN=2049;
static void record(gzFile f,unsigned id,unsigned n,unsigned kind,unsigned ref,
    const std::vector<uint16_t>&w,const std::vector<uint16_t>&x,
    const std::vector<float>&a,const std::vector<float>&b){
 uint64_t h[8]={id,n,kind,ref,kind==2?0:w.size(),kind==2?0:x.size(),a.size(),0};bytes(f,h,sizeof(h));
 if(kind!=2){bytes(f,w.data(),w.size()*2);bytes(f,x.data(),x.size()*2);}
 bytes(f,a.data(),a.size()*4);bytes(f,b.data(),b.size()*4);
}
static bool equal(const std::vector<float>&a,const std::vector<float>&b){return a.size()==b.size()&&!std::memcmp(a.data(),b.data(),a.size()*4);}
int main(int argc,char**argv){
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"hc-half-stage-f16\",\"performance_assessed\":false}");return 0;}
 if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
 int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;
 gzFile archive=gzdopen(fd,"wb1");if(!archive){close(fd);return 2;}
 Owned own;unsigned cases=0,records=0,refusals=0,graphs=0,timed=0;bool complete=false;
 try{
  hipDeviceProp_t device{};check(hipGetDeviceProperties(&device,0));
  require(!std::strncmp(device.gcnArchName,"gfx1151",7)&&device.warpSize==32,"Unexpected target");
  bytes(archive,"LIEHCS01",8);check(hipStreamCreateWithFlags(&own.stream,hipStreamNonBlocking));
  auto*w=own.take<uint16_t>(size_t(M)*K+2*G);auto*x=own.take<uint16_t>(size_t(MaxN)*K+2*G);
  auto*a=own.take<float>(size_t(MaxN)*M+2*G);auto*b=own.take<float>(size_t(MaxN)*M+2*G);
  std::vector<uint16_t>hw,hx;std::vector<float>blank(size_t(MaxN)*M+2*G,-83.125f);
  auto prepare=[&](unsigned n,unsigned pattern,unsigned salt){
   hw.resize(size_t(M)*K+2*G);hx.resize(size_t(n)*K+2*G);uint32_t seed=0x17627d3u+salt*317;
   for(auto* v:{&hw,&hx})for(auto&h:*v){auto q=rng(seed);h=uint16_t((q&0x8000)|((7+q%8)<<10)|(q&1023));
    if(pattern==1)h=uint16_t((q&1)?0x3c00:0xbc00);if(pattern==2)h=0;if(pattern==3)h=uint16_t((q&0x8000)|(1+q%1023));}
   put(w,hw);put(x,hx);
  };
  auto run=[&](const uint16_t*ww,const uint16_t*xx,float*yy,unsigned n,bool half){
   bool ok=half?lie_hip_qwen_hc_down_half_stage_f16(ww,xx,yy,n,M,K,own.stream):
     lie_hip_qwen_hc_down_bk256_f16(ww,xx,yy,n,M,K,own.stream);
   require(ok,"HC launch refused");
  };
  auto launch=[&](unsigned n){run(w+G,x+G,a+G,n,false);run(w+G,x+G,b+G,n,true);};
  auto verify=[&](unsigned n,bool graph){
   auto av=get(a,blank.size()),bv=get(b,blank.size());require(equal(av,bv),"Complete parent/candidate arrays differ");
   for(size_t i=0;i<av.size();++i)if(i<G||i>=G+size_t(n)*M)require(av[i]==blank[i],"Guard/inactive write");else require(std::isfinite(av[i]),"Nonfinite output");
   require(unchanged(w,hw)&&unchanged(x,hx),"Immutable input modified");record(archive,records++,n,0,0,hw,hx,av,bv);
   std::printf("{\"case\":%u,\"rows\":%u,\"graph\":%s,\"exact_bits\":true,\"guards\":true,\"inputs_unchanged\":true}\n",cases++,n,graph?"true":"false");
  };
  unsigned salt=0;
  for(unsigned n:{96u,97u,127u,128u,1023u,1024u,2047u,2048u,2049u}){prepare(n,0,salt++);put(a,blank);put(b,blank);launch(n);check(hipStreamSynchronize(own.stream));verify(n,false);}
  for(unsigned pattern=1;pattern<=3;++pattern){prepare(96,pattern,salt++);put(a,blank);put(b,blank);launch(96);check(hipStreamSynchronize(own.stream));verify(96,false);}
  prepare(2048,0,salt++);hipGraph_t g=nullptr;check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));launch(2048);
  check(hipStreamEndCapture(own.stream,&g));own.graphs.push_back(g);hipGraphExec_t e=nullptr;check(hipGraphInstantiate(&e,g,nullptr,nullptr,0));own.execs.push_back(e);
  for(unsigned replay=0;replay<3;++replay){
   uint32_t seed=0x784dc3u+replay;for(auto&v:hx){auto q=rng(seed);v=uint16_t((q&0x8000)|((8+q%6)<<10)|(q&1023));}put(x,hx);
   put(a,blank);put(b,blank);check(hipGraphLaunch(e,own.stream));check(hipStreamSynchronize(own.stream));verify(2048,true);++graphs;
  }
  auto refuse=[&](const void*ww,const void*xx,float*yy,size_t n,size_t m,size_t k){require(!lie_hip_qwen_hc_down_half_stage_f16(ww,xx,yy,n,m,k,own.stream),"Invalid binding admitted");++refusals;};
  put(b,blank);
  refuse(nullptr,x+G,b+G,2048,M,K);refuse(w+G,nullptr,b+G,2048,M,K);refuse(w+G,x+G,nullptr,2048,M,K);
  refuse(reinterpret_cast<char*>(w+G)+2,x+G,b+G,2048,M,K);refuse(w+G,reinterpret_cast<char*>(x+G)+2,b+G,2048,M,K);refuse(w+G,x+G,reinterpret_cast<float*>(reinterpret_cast<char*>(b+G)+1),2048,M,K);
  for(size_t n:{0u,1u,8u,95u,8193u,0xffffffffu})refuse(w+G,x+G,b+G,n,M,K);
  for(size_t m:{319u,321u})refuse(w+G,x+G,b+G,2048,m,K);
  for(size_t k:{0u,10208u,10272u})refuse(w+G,x+G,b+G,2048,M,k);
  check(hipStreamSynchronize(own.stream));require(unchanged(b,blank),"Rejected binding wrote output");
  std::array<uint16_t*,3>bw,bx;std::array<float*,3>ba,bb;
  std::array<std::vector<uint16_t>,3>sw,sx;std::array<std::vector<float>,3>reference;std::array<unsigned,3>refids;
  for(unsigned bank=0;bank<3;++bank){
   prepare(2048,0,bank+37);sw[bank]=hw;sx[bank]=hx;
   bw[bank]=own.take<uint16_t>(hw.size());bx[bank]=own.take<uint16_t>(hx.size());ba[bank]=own.take<float>(blank.size());bb[bank]=own.take<float>(blank.size());
   put(bw[bank],hw);put(bx[bank],hx);put(ba[bank],blank);put(bb[bank],blank);
   run(bw[bank]+G,bx[bank]+G,ba[bank]+G,2048,false);run(bw[bank]+G,bx[bank]+G,bb[bank]+G,2048,true);check(hipStreamSynchronize(own.stream));
   reference[bank]=get(ba[bank],blank.size());auto out=get(bb[bank],blank.size());require(equal(reference[bank],out),"Timing reference differs");
   refids[bank]=records;record(archive,records++,2048,1,bank,hw,hx,reference[bank],out);
  }
  std::array<hipGraphExec_t,2>chain;
  for(unsigned mode=0;mode<2;++mode){
   hipGraph_t graph=nullptr;check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));
   for(unsigned bank=0;bank<3;++bank)run(bw[bank]+G,bx[bank]+G,(mode?bb[bank]:ba[bank])+G,2048,mode!=0);
   check(hipStreamEndCapture(own.stream,&graph));own.graphs.push_back(graph);hipGraphExec_t exec=nullptr;check(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));own.execs.push_back(exec);chain[mode]=exec;
  }
  hipEvent_t begin=nullptr,end=nullptr;check(hipEventCreate(&begin));check(hipEventCreate(&end));own.events.push_back(begin);own.events.push_back(end);
  for(unsigned round=0;round<14;++round){float ms[2]{};
   for(unsigned order=0;order<2;++order){unsigned mode=(round+order)%2;
    check(hipEventRecord(begin,own.stream));for(unsigned repeat=0;repeat<16;++repeat)check(hipGraphLaunch(chain[mode],own.stream));
    check(hipEventRecord(end,own.stream));check(hipEventSynchronize(end));check(hipEventElapsedTime(&ms[mode],begin,end));
   }
   for(unsigned bank=0;bank<3;++bank){auto av=get(ba[bank],blank.size()),bv=get(bb[bank],blank.size());
    require(equal(reference[bank],av)&&equal(reference[bank],bv),"Timed complete arrays differ");record(archive,records++,2048,2,refids[bank],{}, {},av,bv);timed+=2;
   }
   std::printf("{\"timing_round\":%u,\"warmup\":%s,\"first\":%u,\"calls\":48,\"parent_ms\":%.9g,\"half_stage_ms\":%.9g}\n",round,round<2?"true":"false",round%2,ms[0],ms[1]);
  }
  for(unsigned bank=0;bank<3;++bank)require(unchanged(bw[bank],sw[bank])&&unchanged(bx[bank],sx[bank]),"Timing operand modified");
  complete=true;
 }catch(const std::exception&e){std::fprintf(stderr,"HC half stage: %s\n",e.what());}
 bool retired=own.close();bool closed=gzclose(archive)==Z_OK;
 std::printf("{\"complete\":%s,\"cases\":%u,\"records\":%u,\"graph_replays\":%u,\"refusals\":%u,\"timed_complete_arrays\":%u,\"closed\":%s,\"archive_closed\":%s,\"performance_assessed\":true}\n",complete?"true":"false",cases,records,graphs,refusals,timed,retired?"true":"false",closed?"true":"false");
 return complete&&cases==15&&records==60&&graphs==3&&refusals==17&&timed==84&&retired&&closed?0:1;
}
