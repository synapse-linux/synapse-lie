// SPDX-License-Identifier: MIT
// Original Q8_0/F16 plain output: complete arrays and independent FP64 samples.
// Synthetic numerical qualification only; no model or throughput measurement.
#include "lie/hip_qwen_f16_projection.h"
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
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
#include <string>
#include <vector>

static void require(bool v,const char* m){if(!v)throw std::runtime_error(m);}
static void check(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
constexpr unsigned G=16,M=2560,K=6144;
constexpr std::array<unsigned,6> Rows{1023,1024,1025,2047,2048,2049};
struct Weight{std::uint16_t d;std::int8_t q[32];};
static_assert(sizeof(Weight)==34);
struct Device {
  std::vector<void*> buffers;hipStream_t stream=nullptr;
  hipGraph_t graph=nullptr;hipGraphExec_t replay=nullptr;
  template<class T>T* take(std::size_t n){void* p=nullptr;check(hipMalloc(&p,n*sizeof(T)));buffers.push_back(p);return static_cast<T*>(p);}
  bool close(){bool ok=hipDeviceSynchronize()==hipSuccess;
    if(replay&&hipGraphExecDestroy(replay)!=hipSuccess)ok=false;
    if(graph&&hipGraphDestroy(graph)!=hipSuccess)ok=false;
    if(stream&&hipStreamDestroy(stream)!=hipSuccess)ok=false;
    for(void* p:buffers)if(hipFree(p)!=hipSuccess)ok=false;return ok;}
};
template<class T>static void put(T* p,const std::vector<T>& v){check(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));}
template<class T>static std::vector<T> get(const T* p,std::size_t n){std::vector<T> v(n);check(hipMemcpy(v.data(),p,n*sizeof(T),hipMemcpyDeviceToHost));return v;}
template<class T>static bool immutable(const T* p,const std::vector<T>& v){const auto a=get(p,v.size());return !std::memcmp(a.data(),v.data(),v.size()*sizeof(T));}
static std::uint32_t random_word(std::uint32_t& s){s^=s<<13;s^=s>>17;s^=s<<5;return s;}
static double decode_half_bits(std::uint16_t h){const unsigned e=(h>>10)&31,f=h&1023;const double v=e?std::ldexp(1.0+f/1024.0,int(e)-15):std::ldexp(double(f),-24);return h&0x8000?-v:v;}
static std::uint16_t half_rn(float x){return std::bit_cast<std::uint16_t>(__float2half_rn(x));}
static std::uint64_t differences(const std::vector<float>& a,const std::vector<float>& b){require(a.size()==b.size(),"Output span differs");std::uint64_t n=0;for(std::size_t i=0;i<a.size();++i)n+=std::bit_cast<std::uint32_t>(a[i])!=std::bit_cast<std::uint32_t>(b[i]);return n;}
static std::uint64_t oracle(const std::vector<Weight>& w,const std::vector<std::uint16_t>& x,
    const std::vector<float>& out,unsigned n,double& maximum){
  std::uint64_t bad=0;
  for(unsigned t:{0u,1u,n/2,n-1})for(unsigned r:{0u,1u,M/2,M-1}){
    double sum=0,absolute=0;
    for(unsigned k=0;k<K;++k){const auto& b=w[G+std::size_t(r)*(K/32)+k/32];
      // Independent host decode/rounding, not the kernel's magic half decoder.
      const double weight=decode_half_bits(half_rn(float(decode_half_bits(b.d))*int(b.q[k%32])));
      const double product=weight*decode_half_bits(x[G+std::size_t(t)*K+k]);sum+=product;absolute+=std::abs(product);}
    const double error=std::abs(double(out[G+std::size_t(t)*M+r])-sum);
    maximum=std::max(maximum,error);bad+=!std::isfinite(error)||error>absolute*1e-5+1e-9;
  }return bad;
}
static void bytes(gzFile f,const void* p,unsigned n){require(gzwrite(f,p,n)==int(n),"Output archive write failed");}
static void archive_pair(gzFile f,unsigned trial,unsigned n,const std::vector<float>& a,const std::vector<float>& b){
  const std::uint64_t header[4]{trial,n,M,a.size()};bytes(f,header,sizeof(header));
  const auto* ap=reinterpret_cast<const unsigned char*>(a.data());const auto* bp=reinterpret_cast<const unsigned char*>(b.data());
  for(std::size_t i=0;i<a.size()*4;i+=16384){const auto count=unsigned(std::min<std::size_t>(16384,a.size()*4-i));bytes(f,ap+i,count);bytes(f,bp+i,count);}
}
static void archive_samples(gzFile f,unsigned trial,unsigned n,
    const std::vector<Weight>& w,const std::vector<std::uint16_t>& x,
    const std::vector<float>& a,const std::vector<float>& b){
  const std::uint64_t header[4]{trial,n,M,K};bytes(f,header,sizeof(header));
  for(unsigned r:{0u,1u,M/2,M-1})bytes(f,w.data()+G+std::size_t(r)*(K/32),(K/32)*sizeof(Weight));
  for(unsigned t:{0u,1u,n/2,n-1})bytes(f,x.data()+G+std::size_t(t)*K,K*sizeof(std::uint16_t));
  for(const auto* out:{&a,&b})for(unsigned t:{0u,1u,n/2,n-1})for(unsigned r:{0u,1u,M/2,M-1})bytes(f,out->data()+G+std::size_t(t)*M+r,sizeof(float));
}
int main(int argc,char** argv){
  if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"plain-q8-f16-output-tile\",\"performance_assessed\":false}");return 0;}
  if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
  const int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;
  gzFile archive=gzdopen(fd,"wb1");if(!archive){close(fd);return 2;}
  const std::string sample_path=std::string(argv[2])+".oracle.gz";
  const int sample_fd=open(sample_path.c_str(),O_CREAT|O_EXCL|O_WRONLY,0600);
  if(sample_fd<0){gzclose(archive);return 2;}
  gzFile samples=gzdopen(sample_fd,"wb1");
  if(!samples){close(sample_fd);gzclose(archive);return 2;}
  Device own;unsigned cases=0,graphs=0,refusals=0;bool complete=false,all_ok=true,detector=false;
  try{
    hipDeviceProp_t p{};check(hipGetDeviceProperties(&p,0));require(!std::strncmp(p.gcnArchName,"gfx1151",7)&&p.warpSize==32,"Unexpected target");
    check(hipStreamCreateWithFlags(&own.stream,hipStreamNonBlocking));
    // Weights/input end exactly at the allocation boundary: no hidden suffix.
    auto* w=own.take<Weight>(std::size_t(M)*(K/32)+G);
    std::array<std::uint16_t*,Rows.size()> xs{};std::array<float*,Rows.size()> as{},bs{};
    for(unsigned i=0;i<Rows.size();++i){xs[i]=own.take<std::uint16_t>(std::size_t(Rows[i])*K+G);as[i]=own.take<float>(std::size_t(Rows[i])*M+2*G);bs[i]=own.take<float>(std::size_t(Rows[i])*M+2*G);}
    std::vector<Weight> hw(std::size_t(M)*(K/32)+G);std::vector<std::uint16_t> hx;
    std::vector<float> blank;
    auto prepare=[&](unsigned pattern,unsigned index){
      std::uint32_t seed=0x6cf19d2bu+pattern;const auto n=Rows[index];
      for(auto& b:hw){const auto q=random_word(seed);b.d=std::uint16_t(((9+q%6)<<10)|(q&1023)|((q&1)?0x8000:0));
        if(pattern==1&&q%7==0)b.d=0;
        for(unsigned j=0;j<32;++j)b.q[j]=pattern==1?std::int8_t(j%3==0?127:j%3==1?-128:0):std::int8_t(random_word(seed)&255);}
      hx.resize(std::size_t(n)*K+G);
      for(auto& x:hx){const auto q=random_word(seed);x=std::uint16_t(((9+q%5)<<10)|(q&1023)|((q&1)?0x8000:0));if(pattern==1&&q%11==0)x=0;}
      blank.assign(std::size_t(n)*M+2*G,std::bit_cast<float>(std::uint32_t(0x7fc12345)));
      put(w,hw);put(xs[index],hx);
    };
    auto launch=[&](unsigned index){const auto n=Rows[index];
      require(lie_hip_qwen_dense_f16(w+G,xs[index]+G,as[index]+G,n,M,K,own.stream),"Native binding refused");
      require(lie_hip_qwen_dense_f16_output_variant(true,w+G,xs[index]+G,bs[index]+G,n,M,K,own.stream),"Candidate binding refused");
    };
    auto verify=[&](unsigned index,bool graph){const auto n=Rows[index];auto a=get(as[index],blank.size()),b=get(bs[index],blank.size());
      const auto different=differences(a,b);bool guards=true;std::uint64_t nonfinite=0;
      for(std::size_t i=0;i<a.size();++i)if(i<G||i>=G+std::size_t(n)*M)guards&=std::bit_cast<std::uint32_t>(a[i])==0x7fc12345u&&std::bit_cast<std::uint32_t>(b[i])==0x7fc12345u;else nonfinite+=!std::isfinite(a[i])||!std::isfinite(b[i]);
      double maxa=0,maxb=0;const auto bada=oracle(hw,hx,a,n,maxa),badb=oracle(hw,hx,b,n,maxb);
      const bool inputs_ok=immutable(w,hw)&&immutable(xs[index],hx);
      auto wrong=b;wrong[G]=std::bit_cast<float>(std::bit_cast<std::uint32_t>(wrong[G])^1u);detector=differences(b,wrong)==1;
      archive_pair(archive,cases,n,a,b); // Retain failures before adjudicating.
      archive_samples(samples,cases,n,hw,hx,a,b);
      std::printf("{\"case\":%u,\"rows\":%u,\"graph\":%s,\"retiled\":%s,\"mismatched_values\":%llu,\"nonfinite\":%llu,\"guards\":%s,\"inputs_unchanged\":%s,\"fp64_control_failed\":%llu,\"fp64_candidate_failed\":%llu,\"fp64_samples_per_arm\":16,\"fp64_max_abs\":%.9g}\n",cases,n,graph?"true":"false",n>=1024?"true":"false",static_cast<unsigned long long>(different),static_cast<unsigned long long>(nonfinite),guards?"true":"false",inputs_ok?"true":"false",static_cast<unsigned long long>(bada),static_cast<unsigned long long>(badb),std::max(maxa,maxb));
      ++cases;all_ok&=!different&&!nonfinite&&guards&&inputs_ok&&!bada&&!badb&&detector;
      require(guards&&inputs_ok,"Guard or input immutability failed");
    };
    for(unsigned index=0;index<Rows.size();++index)for(unsigned pattern=0;pattern<2;++pattern){prepare(pattern,index);put(as[index],blank);put(bs[index],blank);launch(index);check(hipStreamSynchronize(own.stream));verify(index,false);}
    constexpr unsigned GraphIndex=4;static_assert(Rows[GraphIndex]==2048);prepare(0,GraphIndex);
    check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));launch(GraphIndex);check(hipStreamEndCapture(own.stream,&own.graph));check(hipGraphInstantiate(&own.replay,own.graph,nullptr,nullptr,0));
    for(unsigned replay=0;replay<3;++replay){for(std::size_t i=G;i<hx.size();++i)hx[i]=half_rn(float(int((i*13+replay*31)%257)-128)/128.0f);put(xs[GraphIndex],hx);put(as[GraphIndex],blank);put(bs[GraphIndex],blank);check(hipGraphLaunch(own.replay,own.stream));check(hipStreamSynchronize(own.stream));verify(GraphIndex,true);++graphs;}
    put(bs[GraphIndex],blank);
    auto refuse=[&](const void* w0,const void* x0,float* y0,std::size_t n,std::size_t m,std::size_t k){require(!lie_hip_qwen_dense_f16_output_variant(true,w0,x0,y0,n,m,k,own.stream),"Invalid binding accepted");++refusals;};
    auto* x=xs[GraphIndex]+G;auto* y=bs[GraphIndex]+G;
    refuse(nullptr,x,y,2048,M,K);refuse(w+G,nullptr,y,2048,M,K);refuse(w+G,x,nullptr,2048,M,K);
    refuse(reinterpret_cast<char*>(w+G)+1,x,y,2048,M,K);refuse(w+G,reinterpret_cast<char*>(x)+2,y,2048,M,K);refuse(w+G,x,reinterpret_cast<float*>(reinterpret_cast<char*>(y)+1),2048,M,K);
    refuse(w+G,x,y,0,M,K);refuse(w+G,x,y,2048,0,K);refuse(w+G,x,y,2048,M,K-1);refuse(w+G,x,y,std::size_t(INT32_MAX)+1,M,K);refuse(w+G,x,y,2048,M,0);refuse(w+G,x,y,2048,std::size_t(INT32_MAX)+1,K);
    check(hipStreamSynchronize(own.stream));require(immutable(bs[GraphIndex],blank),"Refused binding wrote output");complete=true;
  }catch(const std::exception& e){std::fprintf(stderr,"Plain output: %s\n",e.what());}
  const bool closed=own.close();const bool archive_closed=gzclose(archive)==Z_OK;
  const bool oracle_closed=gzclose(samples)==Z_OK;
  std::printf("{\"complete\":%s,\"numerical_pass\":%s,\"cases\":%u,\"graph_replays\":%u,\"refusals\":%u,\"detector_verified\":%s,\"closed\":%s,\"archive_closed\":%s,\"oracle_closed\":%s,\"performance_assessed\":false}\n",complete?"true":"false",all_ok?"true":"false",cases,graphs,refusals,detector?"true":"false",closed?"true":"false",archive_closed?"true":"false",oracle_closed?"true":"false");
  return complete&&all_ok&&cases==15&&graphs==3&&refusals==12&&detector&&closed&&archive_closed&&oracle_closed?0:1;
}
