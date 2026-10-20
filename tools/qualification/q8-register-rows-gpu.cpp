// SPDX-License-Identifier: MIT
// Fixed encoded Q8_0/Q8_1 operands; no model inference or throughput claim.
#include "lie/hip_qwen_vector.h"
#include <hip/hip_runtime_api.h>
#include <zlib.h>
#include <fcntl.h>
#include <unistd.h>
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

static void bytes(gzFile f,const void*p,size_t n){require(gzwrite(f,p,unsigned(n))==int(n),"Archive write failed");}
int main(int argc,char**argv){
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"q8-ar-register-rows\",\"performance_assessed\":false}");return 0;}
 if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
 int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;
 gzFile archive=gzdopen(fd,"wb1");if(!archive){close(fd);return 2;}
 Owned own;unsigned cases=0,refusals=0,graphs=0;bool complete=false,detector=false;
 try{
  hipDeviceProp_t device{};check(hipGetDeviceProperties(&device,0));
  require(!std::strncmp(device.gcnArchName,"gfx1151",7)&&device.warpSize==32,"Unexpected target");
  constexpr unsigned G=16,K=2560,MaxM=16384,Stride=80;
  auto*wa=own.take<Weight>(size_t(MaxM)*Stride+G);auto*wb=own.take<Weight>(size_t(13312)*Stride+G);Weight*w=wa;auto*x=own.take<Input>(Stride+G);
  auto*a=own.take<float>(MaxM+2*G);auto*b=own.take<float>(MaxM+2*G);
  std::vector<Weight>hw;std::vector<Input>hx;std::vector<float>blank(MaxM+2*G,std::bit_cast<float>(uint32_t(0x7fc12345)));
  auto prepare=[&](unsigned pattern,unsigned m){
   w=m==MaxM?wa:wb;hw.resize(size_t(m)*Stride+G);hx.resize(Stride+G);uint32_t seed=0x2812c7a5u+pattern;
   for(auto&v:hw){auto q=rng(seed);v.d=uint16_t(((8+q%9)<<10)|(q&1023)|((q&1)?0x8000:0));
    if(pattern==3)v.d=uint16_t(1+q%1023);if(pattern==4)v.d=0;
    for(unsigned j=0;j<32;++j){v.q[j]=int8_t(rng(seed)&255);if(pattern==1)v.q[j]=j%2?-128:127;if(pattern==2&&j%5)v.q[j]=0;}}
   for(auto&v:hx){auto q=rng(seed);v.ds[0]=uint16_t(((8+q%9)<<10)|(q&1023));v.ds[1]=0;
    if(pattern==3)v.ds[0]=uint16_t(1+q%1023);
    for(unsigned j=0;j<32;++j){v.q[j]=int8_t(rng(seed)&255);if(pattern==1)v.q[j]=j%2?127:-128;if(pattern==2)v.q[j]=j%2?127:-127;}}
   put(w,hw);put(x,hx);
  };
  auto launch=[&](unsigned m,unsigned rows_per_wave){
   lie_qwen_dense_request r{LIE_GGUF_Q8_0,K,m,1,false,0};
   require(lie_hip_qwen_q8_vector_native(w+G,nullptr,x+G,a+G,m,1,K,own.stream)==0,"Parent refused");
   require(lie_hip_qwen_q8_vector_register_rows(w+G,x+G,b+G,&r,rows_per_wave,own.stream)==0,"Candidate refused");
  };
  auto verify=[&](unsigned m,unsigned rows_per_wave,bool graph){
   auto av=get(a,blank.size()),bv=get(b,blank.size());uint64_t different=diff(av,bv),nonfinite=0;bool guards=true;
   for(size_t i=0;i<av.size();++i)if(i<G||i>=G+m)guards&=std::bit_cast<uint32_t>(av[i])==std::bit_cast<uint32_t>(blank[i])&&std::bit_cast<uint32_t>(bv[i])==std::bit_cast<uint32_t>(blank[i]);else nonfinite+=!std::isfinite(av[i])||!std::isfinite(bv[i]);
   double maximum=0;auto bad=oracle(hw,hx,bv,1,m,K,G,maximum);bool immutable=unchanged(w,hw)&&unchanged(x,hx);
   require(!different&&!nonfinite&&guards&&!bad&&immutable,"Complete array/oracle/guard mismatch");
   auto wrong=bv;wrong[G]=std::bit_cast<float>(std::bit_cast<uint32_t>(wrong[G])^1u);detector=diff(av,wrong)==1;
   require(detector,"Bit detector did not reject corruption");
   uint64_t header[4]={cases,m,rows_per_wave,av.size()};bytes(archive,header,sizeof(header));
   const auto*ap=reinterpret_cast<const unsigned char*>(av.data());const auto*bp=reinterpret_cast<const unsigned char*>(bv.data());
   for(size_t offset=0;offset<av.size()*4;offset+=16384){size_t n=std::min<size_t>(16384,av.size()*4-offset);bytes(archive,ap+offset,n);bytes(archive,bp+offset,n);}
   std::printf("{\"case\":%u,\"m\":%u,\"rows_per_wave\":%u,\"graph\":%s,\"mismatched_values\":0,\"guards\":true,\"inputs_unchanged\":true,\"fp64_failed\":0,\"fp64_max_abs\":%.9g}\n",cases,m,rows_per_wave,graph?"true":"false",maximum);++cases;
  };
  check(hipStreamCreateWithFlags(&own.stream,hipStreamNonBlocking));
  for(unsigned m:{16384u,13312u})for(unsigned pattern=0;pattern<5;++pattern){prepare(pattern,m);
   for(unsigned rows_per_wave:{2u,4u}){put(a,blank);put(b,blank);launch(m,rows_per_wave);check(hipStreamSynchronize(own.stream));verify(m,rows_per_wave,false);}}
  prepare(0,MaxM);
  for(unsigned rows_per_wave:{2u,4u}){
   hipGraph_t graph=nullptr;check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));launch(MaxM,rows_per_wave);
   check(hipStreamEndCapture(own.stream,&graph));own.graphs.push_back(graph);hipGraphExec_t exec=nullptr;
   check(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));own.execs.push_back(exec);
  }
  for(unsigned replay=0;replay<3;++replay){
   for(auto&v:hx){for(auto&q:v.q)q=int8_t(int(q)*3+int(replay)+7);v.ds[0]=uint16_t(0x3000+replay*32);}put(x,hx);
   for(unsigned variant=0;variant<2;++variant){put(a,blank);put(b,blank);check(hipGraphLaunch(own.execs[variant],own.stream));check(hipStreamSynchronize(own.stream));verify(MaxM,2u<<variant,true);++graphs;}
  }
  lie_qwen_dense_request request{LIE_GGUF_Q8_0,K,MaxM,1,false,0};
  auto refused=[&](const void*wp,const void*xp,float*yp,const lie_qwen_dense_request*r,unsigned rows_per_wave){require(lie_hip_qwen_q8_vector_register_rows(wp,xp,yp,r,rows_per_wave,own.stream)==-1,"Invalid candidate admitted");++refusals;};
  put(b,blank);
  refused(nullptr,x+G,b+G,&request,4);refused(w+G,nullptr,b+G,&request,4);refused(w+G,x+G,nullptr,&request,4);refused(w+G,x+G,b+G,nullptr,4);
  refused(reinterpret_cast<char*>(w+G)+1,x+G,b+G,&request,4);refused(w+G,reinterpret_cast<char*>(x+G)+2,b+G,&request,4);refused(w+G,x+G,reinterpret_cast<float*>(reinterpret_cast<char*>(b+G)+1),&request,4);
  request.prefill=true;refused(w+G,x+G,b+G,&request,4);request.prefill=false;request.rows=2;refused(w+G,x+G,b+G,&request,4);request.rows=1;
  for(unsigned m:{0u,1u,13311u,16383u,248320u}){request.m=m;refused(w+G,x+G,b+G,&request,4);}request.m=MaxM;
  for(unsigned bad:{0u,32u,2592u,6144u,0x80000000u}){request.k=bad;refused(w+G,x+G,b+G,&request,4);}request.k=K;
  request.storage_type=LIE_GGUF_F16;refused(w+G,x+G,b+G,&request,4);
  request.storage_type=LIE_GGUF_Q8_0;
  for(unsigned bad:{0u,1u,3u,8u})refused(w+G,x+G,b+G,&request,bad);
  check(hipStreamSynchronize(own.stream));require(unchanged(b,blank),"Rejected candidate wrote output");complete=true;
 }catch(const std::exception&e){std::fprintf(stderr,"Q8 register rows: %s\n",e.what());}
 bool retired=own.close();bool closed=gzclose(archive)==Z_OK;
 std::printf("{\"complete\":%s,\"cases\":%u,\"graph_replays\":%u,\"refusals\":%u,\"detector_verified\":%s,\"closed\":%s,\"archive_closed\":%s,\"performance_assessed\":false}\n",complete?"true":"false",cases,graphs,refusals,detector?"true":"false",retired?"true":"false",closed?"true":"false");
 return complete&&cases==26&&graphs==6&&refusals==24&&detector&&retired&&closed?0:1;
}
