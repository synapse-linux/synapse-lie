// SPDX-License-Identifier: MIT
// Fixed encoded original Q8_0/Q8_1 operands, current parent provider object.
// Synthetic numerical/component timing evidence; no model inference.
#include "lie/hip_qwen_q8_planar.h"
#include "lie/hip_qwen_vector.h"
#include <hip/hip_runtime_api.h>
#include <openssl/sha.h>
#include <zlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
static void check(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
static void require(bool b,const char*s){if(!b)throw std::runtime_error(s);}
struct Weight{uint16_t d;int8_t q[32];};
struct alignas(4) Input{uint16_t ds[2];int8_t q[32];};
static_assert(sizeof(Weight)==34&&sizeof(Input)==36);
struct Owned{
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
static uint32_t mix(uint32_t x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);}
static double half_value(uint16_t h){unsigned e=(h>>10)&31,f=h&1023;double v=e?std::ldexp(1.0+f/1024.0,int(e)-15):std::ldexp(double(f),-24);return h&0x8000?-v:v;}
static std::string digest(const void*p,size_t n){unsigned char bytes[SHA256_DIGEST_LENGTH];SHA256(static_cast<const unsigned char*>(p),n,bytes);char text[65];for(unsigned i=0;i<32;++i)std::snprintf(text+2*i,3,"%02x",bytes[i]);return text;}
template<class T>static void put(T*d,const std::vector<T>&v,hipStream_t stream){check(hipMemcpyAsync(d,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice,stream));}
template<class T>static std::vector<T>get(const T*d,size_t n){std::vector<T>v(n);check(hipMemcpy(v.data(),d,n*sizeof(T),hipMemcpyDeviceToHost));return v;}
static uint64_t differences(const std::vector<float>&a,const std::vector<float>&b){require(a.size()==b.size(),"Span mismatch");uint64_t n=0;for(size_t i=0;i<a.size();++i)n+=std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i]);return n;}
static void bytes(gzFile f,const void*p,size_t n){require(n<=INT_MAX&&gzwrite(f,p,unsigned(n))==int(n),"Archive write failed");}
static Weight weight_at(uint32_t b,unsigned pattern){Weight w;uint32_t z=mix(b+0x65fc412du+pattern*0x157u);
 w.d=uint16_t(((8+z%9)<<10)|(z&1023)|(z&1?0x8000:0));
 if(pattern==1)w.d=uint16_t((z%4==0?0:1+z%1023)|(z&1?0x8000:0));
 for(unsigned j=0;j<32;++j)w.q[j]=std::bit_cast<int8_t>(uint8_t(mix(z+j*0x173u)));
 return w;}
static std::vector<Input>input_at(unsigned pattern){std::vector<Input>v(80);for(unsigned b=0;b<v.size();++b){uint32_t z=mix(b+pattern*0x16384u+0x1237u);v[b].ds[0]=uint16_t((11+z%5)*1024+(z&1023));v[b].ds[1]=uint16_t(z);
 for(unsigned j=0;j<32;++j)v[b].q[j]=std::bit_cast<int8_t>(uint8_t(mix(z+j*0x321u)));}return v;}
int main(int argc,char**argv){
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"q8-planar-vocabulary-native-dpp\",\"m\":248320,\"k\":2560}");return 0;}
 if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
 int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;
 gzFile archive=gzdopen(fd,"wb1");if(!archive){close(fd);return 2;}
 Owned own;bool complete=false,detector=false;unsigned pairs=0,graph_replays=0,pack_cases=0,refusals=0;
 try{
  hipDeviceProp_t device{};check(hipGetDeviceProperties(&device,0));require(!std::strncmp(device.gcnArchName,"gfx1151",7)&&device.warpSize==32,"Unexpected target");
  check(hipStreamCreateWithFlags(&own.stream,hipStreamNonBlocking));
  // Small exact-allocation packing tails, and all65536 scale bit patterns.
  auto*small_w=own.take<Weight>(65536);auto*small_p=own.take<unsigned char>(65536*34);
  for(unsigned m:{1u,255u,256u,257u,65536u}){
   lie_qwen_q8_planar_plan p{};require(lie_qwen_q8_planar_plan_make(m,32,SIZE_MAX,&p),"Packing plan refused");
   std::vector<Weight>w(m);for(unsigned b=0;b<m;++b){w[b]=weight_at(b,0);w[b].d=uint16_t(b);}
   put(small_w,w,own.stream);check(hipMemsetAsync(small_p,0xa5,65536*34,own.stream));
   require(lie_hip_qwen_q8_planar_pack(small_w,p.source_bytes,small_p,p.mirror_bytes,&p,own.stream)==0,"Pack refused");check(hipStreamSynchronize(own.stream));
   auto mirror=get(small_p,65536*34);for(unsigned b=0;b<m;++b){
    const bool codes_equal=!std::memcmp(mirror.data()+b*32,w[b].q,32);
    const bool scale_equal=!std::memcmp(mirror.data()+p.scales_offset+b*2,&w[b].d,2);
    if(!codes_equal||!scale_equal){uint16_t actual=0;std::memcpy(&actual,mirror.data()+p.scales_offset+b*2,2);
     std::fprintf(stderr,"Packing mismatch block=%u blocks=%u codes_equal=%d scale_equal=%d expected_scale=0x%04x actual_scale=0x%04x\n",b,m,int(codes_equal),int(scale_equal),unsigned(w[b].d),unsigned(actual));
     auto source=get(small_w,m);std::fprintf(stderr,"Original source scale=0x%04x source_unchanged=%d\n",unsigned(source[b].d),int(!std::memcmp(source.data(),w.data(),m*34)));
     throw std::runtime_error("Packing bit mismatch");}}
   for(size_t i=p.mirror_bytes;i<mirror.size();++i)require(mirror[i]==0xa5,"Packing tail guard changed");
   auto original=get(small_w,m);require(!std::memcmp(original.data(),w.data(),m*34),"Packing source changed");++pack_cases;
   std::printf("{\"packing_case\":%u,\"blocks\":%u,\"all_scale_bits\":%s,\"guards\":true}\n",pack_cases,m,m==65536?"true":"false");
  }
  constexpr unsigned M=248320,K=2560,G=16,Calls=8;
  lie_qwen_q8_planar_plan p{};require(lie_qwen_q8_planar_plan_make(M,K,SIZE_MAX,&p),"Vocabulary plan refused");
  lie_qwen_dense_request request{LIE_GGUF_Q8_0,K,M,1,false,0};
  auto*w=own.take<Weight>(p.blocks);auto*mirror=own.take<unsigned char>(p.mirror_bytes+128);
  auto*x=own.take<Input>(80);auto*a=own.take<float>(size_t(Calls)*M+2*G);auto*b=own.take<float>(size_t(Calls)*M+2*G);
  std::vector<float>blank(size_t(Calls)*M+2*G,-83.125f);
  std::vector<Weight>hw(p.blocks);std::vector<Input>hx;
  auto launch=[&](unsigned arm,unsigned call){float*out=(arm?b:a)+G+size_t(call)*M;
   int status=arm?lie_hip_qwen_q8_planar_vocabulary(mirror+64,p.mirror_bytes,x,80*36,out,M*4,&request,&p,own.stream):lie_hip_qwen_q8_vector_native(w,nullptr,x,out,M,1,K,own.stream);
   require(status==0,"Consumer refused");};
  auto verify=[&](unsigned count,unsigned pattern,bool graph,bool timed){
   auto av=get(a,blank.size()),bv=get(b,blank.size());uint64_t bad=differences(av,bv);require(bad==0,"Full output differs from current parent");
   for(size_t i=0;i<av.size();++i){if(i<G||i>=G+size_t(count)*M)require(av[i]==blank[i]&&bv[i]==blank[i],"Output guard changed");else require(std::isfinite(av[i])&&std::isfinite(bv[i]),"Non-finite output");}
   auto wrong=bv;wrong[G+M/2]=std::bit_cast<float>(std::bit_cast<uint32_t>(wrong[G+M/2])^1u);require(differences(av,wrong)==1,"Negative bit control failed");detector=true;
   double maximum=0;for(unsigned row:{0u,1u,31u,32u,M/2,M-1}){double sum=0,abs=0;
    for(unsigned kb=0;kb<80;++kb){const auto&v=hw[size_t(row)*80+kb];const auto&u=hx[kb];double scale=half_value(v.d)*half_value(u.ds[0]);
     for(unsigned j=0;j<32;++j){double q=scale*int(v.q[j])*int(u.q[j]);sum+=q;abs+=std::abs(q);}}
    double error=std::abs(double(bv[G+row])-sum);maximum=std::max(maximum,error);require(std::isfinite(error)&&error<=abs*1e-5+1e-9,"FP64 oracle failed");
    std::printf("{\"oracle_pair\":%u,\"row\":%u,\"expected_fp64\":%.17g,\"sum_abs\":%.17g,\"actual\":%.17g}\n",pairs,row,sum,abs,double(bv[G+row]));}
   uint64_t header[5]={pairs,pattern,count,av.size(),uint64_t(timed)};bytes(archive,header,sizeof(header));
   // Actual encoded rows/input, not a separately generated FP64 checksum.
   // The independent reviewer binds these witnesses to the archived outputs.
   for(unsigned row:{0u,1u,31u,32u,M/2,M-1})
    bytes(archive,hw.data()+size_t(row)*80,80*sizeof(Weight));
   bytes(archive,hx.data(),hx.size()*sizeof(Input));
   for(size_t offset=0;offset<av.size()*4;offset+=16384){size_t n=std::min<size_t>(16384,av.size()*4-offset);bytes(archive,reinterpret_cast<unsigned char*>(av.data())+offset,n);bytes(archive,reinterpret_cast<unsigned char*>(bv.data())+offset,n);}
   std::printf("{\"pair\":%u,\"pattern\":%u,\"calls\":%u,\"graph\":%s,\"timed\":%s,\"mismatched_values\":0,\"guards\":true,\"fp64_failed\":0,\"fp64_max_abs\":%.9g}\n",pairs,pattern,count,graph?"true":"false",timed?"true":"false",maximum);++pairs;
  };
  for(unsigned pattern:{1u,0u}){
   for(unsigned block=0;block<p.blocks;++block)hw[block]=weight_at(block,pattern);put(w,hw,own.stream);hx=input_at(pattern);put(x,hx,own.stream);
   const auto source_sha=digest(hw.data(),p.source_bytes);check(hipMemsetAsync(mirror,0xa5,p.mirror_bytes+128,own.stream));
   hipEvent_t begin=nullptr,end=nullptr;check(hipEventCreate(&begin));check(hipEventCreate(&end));own.events.push_back(begin);own.events.push_back(end);
   check(hipEventRecord(begin,own.stream));require(lie_hip_qwen_q8_planar_pack(w,p.source_bytes,mirror+64,p.mirror_bytes,&p,own.stream)==0,"Pack refused");check(hipEventRecord(end,own.stream));check(hipEventSynchronize(end));float packing_ms=0;check(hipEventElapsedTime(&packing_ms,begin,end));
   auto hm=get(mirror,p.mirror_bytes+128);for(unsigned block=0;block<p.blocks;++block){require(!std::memcmp(hm.data()+64+size_t(block)*32,hw[block].q,32)&&!std::memcmp(hm.data()+64+p.scales_offset+size_t(block)*2,&hw[block].d,2),"Vocabulary mirror bits differ");}
   for(unsigned i=0;i<64;++i)require(hm[i]==0xa5&&hm[64+p.mirror_bytes+i]==0xa5,"Mirror guard changed");
   const auto packed_sha=digest(hm.data()+64,p.mirror_bytes);hm.clear();hm.shrink_to_fit();
   std::printf("{\"operands\":true,\"pattern\":%u,\"source_sha256\":\"%s\",\"mirror_sha256\":\"%s\",\"input_sha256\":\"%s\",\"packing_ms\":%.9g,\"mirror_bytes\":%zu,\"all_bits_equal\":true}\n",pattern,source_sha.c_str(),packed_sha.c_str(),digest(hx.data(),hx.size()*36).c_str(),double(packing_ms),p.mirror_bytes);
   put(a,blank,own.stream);put(b,blank,own.stream);launch(0,0);launch(1,0);check(hipStreamSynchronize(own.stream));verify(1,pattern,false,false);
   if(pattern==0){
    // Graph replay changes activation bits while the immutable mirror remains.
    for(unsigned arm=0;arm<2;++arm){hipGraph_t graph=nullptr;check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));for(unsigned call=0;call<Calls;++call)launch(arm,call);check(hipStreamEndCapture(own.stream,&graph));own.graphs.push_back(graph);hipGraphExec_t exec=nullptr;check(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));own.execs.push_back(exec);}
    for(unsigned replay=0;replay<3;++replay){hx=input_at(2+replay);put(x,hx,own.stream);put(a,blank,own.stream);put(b,blank,own.stream);for(auto exec:own.execs)check(hipGraphLaunch(exec,own.stream));check(hipStreamSynchronize(own.stream));verify(Calls,2+replay,true,false);++graph_replays;}
    // Numerical and changed-input graph checks above precede timing.
    hx=input_at(0);put(x,hx,own.stream);
    for(unsigned round=0;round<8;++round){float ms[2]{};put(a,blank,own.stream);put(b,blank,own.stream);
     for(unsigned pos=0;pos<2;++pos){unsigned arm=pos^(round&1);check(hipEventRecord(begin,own.stream));check(hipGraphLaunch(own.execs[arm],own.stream));check(hipEventRecord(end,own.stream));check(hipEventSynchronize(end));check(hipEventElapsedTime(&ms[arm],begin,end));}
     verify(Calls,0,true,round>=2);std::printf("{\"timing_round\":%u,\"warmup\":%s,\"first_arm\":%u,\"calls\":%u,\"native_ms\":%.9g,\"planar_ms\":%.9g}\n",round,round<2?"true":"false",round&1,Calls,double(ms[0]),double(ms[1]));}
   }
   auto after=get(w,p.blocks);require(digest(after.data(),p.source_bytes)==source_sha,"Original weights changed");
   auto packed_after=get(mirror+64,p.mirror_bytes);require(digest(packed_after.data(),packed_after.size())==packed_sha,"Mirror changed during consumption");
   auto input_after=get(x,80);require(!std::memcmp(input_after.data(),hx.data(),hx.size()*36),"Input changed");
  }
  auto refuse=[&](const void*mp,size_t mn,const void*xp,size_t xn,float*yp,size_t yn,const lie_qwen_dense_request*r,const lie_qwen_q8_planar_plan*plan){require(lie_hip_qwen_q8_planar_vocabulary(mp,mn,xp,xn,yp,yn,r,plan,own.stream)==-1,"Invalid consumer admitted");++refusals;};
  put(b,blank,own.stream);refuse(nullptr,p.mirror_bytes,x,2880,b+G,M*4,&request,&p);refuse(mirror+64,p.mirror_bytes-1,x,2880,b+G,M*4,&request,&p);refuse(mirror+64,p.mirror_bytes,x,2879,b+G,M*4,&request,&p);refuse(mirror+64,p.mirror_bytes,x,2880,b+G,M*4-1,&request,&p);
  refuse(mirror+65,p.mirror_bytes,x,2880,b+G,M*4,&request,&p);refuse(mirror+64,p.mirror_bytes,reinterpret_cast<char*>(x)+2,2880,b+G,M*4,&request,&p);
  refuse(mirror+64,p.mirror_bytes,x,2880,reinterpret_cast<float*>(mirror+64),M*4,&request,&p);
  request.prefill=true;refuse(mirror+64,p.mirror_bytes,x,2880,b+G,M*4,&request,&p);request.prefill=false;request.rows=2;refuse(mirror+64,p.mirror_bytes,x,2880,b+G,M*4,&request,&p);request.rows=1;
  auto wrong=p;++wrong.scales_offset;refuse(mirror+64,p.mirror_bytes,x,2880,b+G,M*4,&request,&wrong);
  for(unsigned i=0;i<4;++i){int status=i==0?lie_hip_qwen_q8_planar_pack(w,p.source_bytes-1,mirror+64,p.mirror_bytes,&p,own.stream):i==1?lie_hip_qwen_q8_planar_pack(w,p.source_bytes,w,p.mirror_bytes,&p,own.stream):i==2?lie_hip_qwen_q8_planar_pack(w,p.source_bytes,mirror+65,p.mirror_bytes,&p,own.stream):lie_hip_qwen_q8_planar_pack(w,p.source_bytes,mirror+64,p.mirror_bytes,&wrong,own.stream);require(status==-1,"Invalid pack admitted");++refusals;}
  check(hipStreamSynchronize(own.stream));auto untouched=get(b,blank.size());require(!std::memcmp(untouched.data(),blank.data(),blank.size()*4),"Refused consumer wrote output");complete=true;
 }catch(const std::exception&e){std::fprintf(stderr,"Q8 planar: %s\n",e.what());}
 bool retired=own.close(),closed=gzclose(archive)==Z_OK;
 std::printf("{\"complete\":%s,\"pairs\":%u,\"graph_replays\":%u,\"packing_cases\":%u,\"refusals\":%u,\"detector_verified\":%s,\"closed\":%s,\"archive_closed\":%s,\"model_inference\":false}\n",complete?"true":"false",pairs,graph_replays,pack_cases,refusals,detector?"true":"false",retired?"true":"false",closed?"true":"false");
 return complete&&pairs==13&&graph_replays==3&&pack_cases==5&&refusals==14&&detector&&retired&&closed?0:1;
}
