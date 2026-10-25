// SPDX-License-Identifier: MIT
// Synthetic full encoded operands; current64-thread native versus planar loads.
// Common fixture/oracle helpers retain the q8-fixed-k-gpu.cpp contract.
#include "lie/hip_qwen_vector.h"
#include "lie/hip_qwen_q8_planar.h"
#include "q8-k-planar-probe.h"
#include "q8-k-planar-graph.h"
#include <string>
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
static constexpr unsigned G=16,K=2560,MaxM=16384,Stride=80,MG=64;
static constexpr const char *Names[]={
 "_ZN3lie8qwen_hip6vectorL28mul_mat_vec_q8_k_cooperativeEPKNS_11hip_formats10block_q8_0EPKNS2_10block_q8_1EPf",
 "_ZN3lie8qwen_hip6vectorL23mul_mat_vec_q8_k_planarEPKiPKtPKNS_11hip_formats10block_q8_1EPf"};
static void record(gzFile f,uint64_t id,unsigned m,unsigned kind,unsigned ref,
 const std::vector<Weight>&w,const std::vector<Input>&x,
 const std::vector<unsigned char>&packed,const std::vector<float>&a,const std::vector<float>&b) {
 uint64_t header[8]={id,m,kind,ref,w.size(),x.size(),packed.size(),a.size()};
 bytes(f,header,sizeof(header));bytes(f,w.data(),w.size()*sizeof(Weight));
 bytes(f,x.data(),x.size()*sizeof(Input));bytes(f,packed.data(),packed.size());
 bytes(f,a.data(),a.size()*4);bytes(f,b.data(),b.size()*4);
}
static void graph_check(hipGraph_t g,hipStream_t stream,const char *label,
 const std::vector<lie_q8_k_planar_graph_binding>&bindings,int timing_arm=-1) {
 const unsigned chains=bindings.size();const bool timing=timing_arm>=0;
 require((timing&&chains==3&&timing_arm<2)||(!timing&&chains==2),"Graph scope differs");
 size_t count=0;check(hipGraphGetNodes(g,nullptr,&count));require(count==chains,"Graph node count differs");
 std::vector<hipGraphNode_t>nodes(count);check(hipGraphGetNodes(g,nodes.data(),&count));
 std::vector<unsigned>ids(count);unsigned seen=0;
 for(unsigned bank=0;bank<chains;++bank) {
  const auto &b=bindings[bank];
  std::printf("{\"graph_bank\":\"%s\",\"bank\":%u,\"m\":%u,\"k\":%u,\"source\":%llu,\"mirror\":%llu,\"input\":%llu,\"output\":%llu,\"source_bytes\":%zu,\"mirror_bytes\":%zu,\"input_bytes\":%zu,\"output_bytes\":%zu,\"scales_offset\":%zu}\n",
    label,bank,b.plan.m,b.plan.k,(unsigned long long)(uintptr_t)b.source,
    (unsigned long long)(uintptr_t)b.io.mirror,(unsigned long long)(uintptr_t)b.io.input,
    (unsigned long long)(uintptr_t)b.io.output,b.source_bytes,b.io.mirror_bytes,
    b.io.input_bytes,b.io.output_bytes,b.plan.scales_offset);
 }
 for(size_t i=0;i<count;++i) {
  hipGraphNodeType type{};check(hipGraphNodeGetType(nodes[i],&type));require(type==hipGraphNodeTypeKernel,"Non-kernel graph node");
  hipKernelNodeParams p{};check(hipGraphKernelNodeGetParams(nodes[i],&p));
  const char *name=hipKernelNameRefByPtr(p.func,stream);require(name,"Missing graph symbol");
  const uint32_t grid[]={p.gridDim.x,p.gridDim.y,p.gridDim.z},block[]={p.blockDim.x,p.blockDim.y,p.blockDim.z};bool found=false;
  for(unsigned bank=0;bank<chains;++bank) {
   const unsigned arm=timing?unsigned(timing_arm):bank;const unsigned n=arm?4:3;
   if(!(seen&(1u<<bank))&&!std::strcmp(name,Names[arm])&&lie_q8_k_planar_graph_node(&bindings[bank],arm,p.kernelParams,n,grid,block,p.sharedMemBytes)) {
    ids[i]=bank;seen|=1u<<bank;found=true;
    std::printf("{\"graph_node\":\"%s\",\"bank\":%u,\"arm\":%u,\"symbol\":\"%s\",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"dynamic_lds\":%zu,\"arguments\":[",label,bank,arm,name,grid[0],grid[1],grid[2],block[0],block[1],block[2],size_t(p.sharedMemBytes));
    for(unsigned j=0;j<n;++j){uintptr_t v;std::memcpy(&v,p.kernelParams[j],sizeof(v));std::printf("%s%llu",j?",":"",(unsigned long long)v);}std::puts("]}");break;
   }
  }
  require(found,"Wrong graph symbol/arguments/geometry or bank");
 }
 require(seen==(1u<<chains)-1,"Missing graph bank");
 size_t ec=0;check(hipGraphGetEdges(g,nullptr,nullptr,&ec));require(ec==chains-1,"Graph edge count differs");
 std::vector<hipGraphNode_t>from(ec),to(ec);check(hipGraphGetEdges(g,from.data(),to.data(),&ec));unsigned edges=0;
 for(size_t i=0;i<ec;++i) {
  auto fi=std::find(nodes.begin(),nodes.end(),from[i]),ti=std::find(nodes.begin(),nodes.end(),to[i]);require(fi!=nodes.end()&&ti!=nodes.end(),"Unknown graph edge");
  unsigned a=ids[fi-nodes.begin()],b=ids[ti-nodes.begin()];require(b==a+1&&!(edges&(1u<<a)),"Wrong graph dependency");edges|=1u<<a;
  std::printf("{\"graph_edge\":\"%s\",\"from\":%u,\"to\":%u}\n",label,a,b);
 }
 require(edges==(1u<<(chains-1))-1,"Missing graph dependency");
}
int main(int argc,char **argv) {
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"q8-input-two-wave-planar\",\"control_threads\":64,\"candidate_threads\":64}");return 0;}
 if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
 int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;
 gzFile archive=gzdopen(fd,"wb1");if(!archive){close(fd);return 2;}
 Owned own;unsigned records=0,cases=0,graphs=0,timed=0,pack_cases=0,refusals=0;bool complete=false;
 try {
  hipDeviceProp_t device{};check(hipGetDeviceProperties(&device,0));require(!std::strncmp(device.gcnArchName,"gfx1151",7)&&device.warpSize==32,"Unexpected device");
  check(hipStreamCreateWithFlags(&own.stream,hipStreamNonBlocking));bytes(archive,"LIEQ8P02",8);
  auto *w=own.take<Weight>(size_t(MaxM)*Stride+2*G),*small_w=own.take<Weight>(65536+2*G);
  auto *x=own.take<Input>(Stride+2*G);auto *a=own.take<float>(MaxM+2*G),*b=own.take<float>(MaxM+2*G);
  auto *packed=own.take<unsigned char>(size_t(MaxM)*Stride*34+2*MG),*small_p=own.take<unsigned char>(65536*34+2*MG);
  // Exhaustive scales are packing-only: NaNs/sign bits must not be converted.
  for(unsigned m:{1u,255u,256u,257u,65536u}) {
   lie_qwen_q8_planar_plan p{};require(lie_qwen_q8_planar_plan_make(m,32,SIZE_MAX,&p),"Small pack plan refused");
   std::vector<Weight>hw(m+2*G);uint32_t seed=0x364;
   for(unsigned i=0;i<hw.size();++i){hw[i].d=uint16_t(i-G);for(auto &q:hw[i].q)q=int8_t(rng(seed));}
   put(small_w,hw);check(hipMemsetAsync(small_p,0xa5,p.mirror_bytes+2*MG,own.stream));
   require(!lie_hip_qwen_q8_planar_pack(small_w+G,p.source_bytes,small_p+MG,p.mirror_bytes,&p,own.stream),"Small pack refused");check(hipStreamSynchronize(own.stream));
   auto pm=get(small_p,p.mirror_bytes+2*MG);
   for(unsigned i=0;i<m;++i)require(!std::memcmp(pm.data()+MG+size_t(i)*32,hw[G+i].q,32)&&!std::memcmp(pm.data()+MG+p.scales_offset+size_t(i)*2,&hw[G+i].d,2),"Small pack bits differ");
   for(unsigned i=0;i<MG;++i)require(pm[i]==0xa5&&pm[MG+p.mirror_bytes+i]==0xa5,"Small pack guard changed");
   require(unchanged(small_w,hw),"Small pack source changed");record(archive,records++,m,3,0,hw,{},pm,{},{});++pack_cases;
   std::printf("{\"packing_case\":%u,\"blocks\":%u,\"scale_bits_exact\":true,\"guards\":true}\n",pack_cases,m);
  }
  std::vector<Weight>hw;std::vector<Input>hx;std::vector<unsigned char>hm;
  std::vector<float>blank(MaxM+2*G,-83.125f);
  lie_qwen_q8_planar_plan plan{};
  hipEvent_t begin=nullptr,end=nullptr;check(hipEventCreate(&begin));check(hipEventCreate(&end));own.events.push_back(begin);own.events.push_back(end);
  auto prepare=[&](unsigned pattern,unsigned m,unsigned salt=0) {
   std::fill(blank.begin(),blank.end(),-83.125f);std::fill(blank.begin()+G,blank.begin()+G+m,std::bit_cast<float>(0x7fc0a5a5u));
   hw.resize(size_t(m)*Stride+2*G);hx.resize(Stride+2*G);uint32_t seed=0x2812c7a5u+pattern+salt*317;
   for(auto &v:hw){auto q=rng(seed);v.d=uint16_t(((8+q%9)<<10)|(q&1023)|((q&1)?0x8000:0));if(pattern==3)v.d=uint16_t(1+q%1023);if(pattern==4)v.d=0;
    for(unsigned j=0;j<32;++j){v.q[j]=int8_t(rng(seed));if(pattern==1)v.q[j]=j%2?-128:127;if(pattern==2&&j%5)v.q[j]=0;}}
   for(auto &v:hx){auto q=rng(seed);v.ds[0]=uint16_t(((8+q%9)<<10)|(q&1023));v.ds[1]=0;if(pattern==3)v.ds[0]=uint16_t(1+q%1023);
    for(unsigned j=0;j<32;++j){v.q[j]=int8_t(rng(seed));if(pattern==1)v.q[j]=j%2?127:-128;if(pattern==2)v.q[j]=j%2?127:-127;}}
   require(lie_qwen_q8_planar_plan_make(m,K,SIZE_MAX,&plan),"Plan refused");put(w,hw);put(x,hx);
   check(hipMemsetAsync(packed,0xa5,plan.mirror_bytes+2*MG,own.stream));
   check(hipEventRecord(begin,own.stream));require(!lie_hip_qwen_q8_planar_pack(w+G,plan.source_bytes,packed+MG,plan.mirror_bytes,&plan,own.stream),"Pack refused");
   check(hipEventRecord(end,own.stream));check(hipEventSynchronize(end));float ms=0;check(hipEventElapsedTime(&ms,begin,end));
   hm=get(packed,plan.mirror_bytes+2*MG);
   for(unsigned i=0;i<plan.blocks;++i)require(!std::memcmp(hm.data()+MG+size_t(i)*32,hw[G+i].q,32)&&!std::memcmp(hm.data()+MG+plan.scales_offset+size_t(i)*2,&hw[G+i].d,2),"Full pack bits differ");
   for(unsigned i=0;i<MG;++i)require(hm[i]==0xa5&&hm[MG+plan.mirror_bytes+i]==0xa5,"Pack guard changed");
   std::printf("{\"packing_ms\":%.9g,\"m\":%u,\"pattern\":%u,\"salt\":%u,\"mirror_bytes\":%zu}\n",ms,m,pattern,salt,plan.mirror_bytes);
  };
  auto binding=[&](const Weight *ww,const Input *xx,const unsigned char *pp,float *yy,unsigned m) {
   lie_q8_k_planar_graph_binding v{};v.request={LIE_GGUF_Q8_0,K,m,1,false,0};require(lie_qwen_q8_planar_plan_make(m,K,SIZE_MAX,&v.plan),"Binding plan refused");
   v.source=ww;v.source_bytes=v.plan.source_bytes;v.io={pp,xx,yy,v.plan.mirror_bytes,Stride*sizeof(Input),m*sizeof(float)};return v;
  };
  auto run=[&](const lie_q8_k_planar_graph_binding &v,unsigned arm) {
   int rc=arm?lie_qualify_q8_k_planar(&v.io,&v.request,&v.plan,own.stream):lie_hip_qwen_q8_vector_k_cooperative(v.source,v.io.input,v.io.output,&v.request,own.stream);
   require(rc==0,"Consumer refused");
  };
  auto launch=[&](unsigned m) {run(binding(w+G,x+G,packed+MG,a+G,m),0);run(binding(w+G,x+G,packed+MG,b+G,m),1);};
  std::vector<float>previous;
  auto verify=[&](unsigned m,bool changed) {
   auto av=get(a,blank.size()),bv=get(b,blank.size());require(!diff(av,bv),"Full output differs");
   for(size_t i=0;i<av.size();++i)if(i<G||i>=G+m)require(av[i]==blank[i],"Output guard changed");else require(std::isfinite(av[i]),"Nonfinite output");
   double maximum=0;require(!oracle(hw,hx,bv,1,m,K,G,maximum),"Encoded FP64 oracle differs");
   auto wrong=bv;wrong[G+m/2]=std::bit_cast<float>(std::bit_cast<uint32_t>(wrong[G+m/2])^1u);require(diff(av,wrong)==1,"Bit rejection control failed");
   if(changed)require(!previous.empty()&&diff(previous,bv)>0,"Graph did not consume changed activation");previous=bv;
   require(unchanged(w,hw)&&unchanged(x,hx)&&unchanged(packed,hm),"Immutable operand changed");
   record(archive,records++,m,0,0,hw,hx,hm,av,bv);std::printf("{\"case\":%u,\"m\":%u,\"changed_graph\":%s,\"fp64_max_abs\":%.9g}\n",cases++,m,changed?"true":"false",maximum);
  };
  for(unsigned m:{16384u,13312u})for(unsigned pattern=0;pattern<5;++pattern){prepare(pattern,m);put(a,blank);put(b,blank);launch(m);check(hipStreamSynchronize(own.stream));verify(m,false);}
  prepare(0,MaxM);put(a,blank);put(b,blank);launch(MaxM);check(hipStreamSynchronize(own.stream));previous=get(b,blank.size());
  hipGraph_t graph=nullptr;check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));launch(MaxM);check(hipStreamEndCapture(own.stream,&graph));own.graphs.push_back(graph);
  graph_check(graph,own.stream,"changed",{binding(w+G,x+G,packed+MG,a+G,MaxM),binding(w+G,x+G,packed+MG,b+G,MaxM)});
  hipGraphExec_t exec=nullptr;check(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));own.execs.push_back(exec);
  for(unsigned replay=0;replay<3;++replay){for(auto &v:hx){for(auto &q:v.q)q=int8_t(int(q)*3+int(replay)+7);v.ds[0]=uint16_t(0x3000+replay*32);}put(x,hx);put(a,blank);put(b,blank);check(hipGraphLaunch(exec,own.stream));check(hipStreamSynchronize(own.stream));verify(MaxM,true);++graphs;}
  // The same captured graphs that are checked here are the timed executables.
  for(unsigned m:{16384u,13312u}) {
   std::array<Weight*,3>bw;std::array<Input*,3>bx;std::array<unsigned char*,3>bp;
   std::array<float*,3>ba,bb;std::array<std::vector<Weight>,3>sw;std::array<std::vector<Input>,3>sx;
   std::array<std::vector<unsigned char>,3>sp;std::array<std::vector<float>,3>reference;std::array<unsigned,3>refids;
   for(unsigned bank=0;bank<3;++bank){prepare(0,m,bank+23);sw[bank]=hw;sx[bank]=hx;sp[bank]=hm;
    bw[bank]=own.take<Weight>(hw.size());bx[bank]=own.take<Input>(hx.size());bp[bank]=own.take<unsigned char>(hm.size());ba[bank]=own.take<float>(blank.size());bb[bank]=own.take<float>(blank.size());
    put(bw[bank],hw);put(bx[bank],hx);put(bp[bank],hm);put(ba[bank],blank);put(bb[bank],blank);
    run(binding(bw[bank]+G,bx[bank]+G,bp[bank]+MG,ba[bank]+G,m),0);run(binding(bw[bank]+G,bx[bank]+G,bp[bank]+MG,bb[bank]+G,m),1);check(hipStreamSynchronize(own.stream));
    reference[bank]=get(ba[bank],blank.size());auto bv=get(bb[bank],blank.size());double error=0;require(!diff(reference[bank],bv)&&!oracle(hw,hx,bv,1,m,K,G,error),"Timing reference invalid");
    refids[bank]=records;record(archive,records++,m,1,bank,hw,hx,hm,reference[bank],bv);
   }
   std::array<hipGraphExec_t,2>chain;
   for(unsigned arm=0;arm<2;++arm){std::vector<lie_q8_k_planar_graph_binding>bindings;
    for(unsigned bank=0;bank<3;++bank)bindings.push_back(binding(bw[bank]+G,bx[bank]+G,bp[bank]+MG,(arm?bb[bank]:ba[bank])+G,m));
    hipGraph_t g=nullptr;check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));for(auto &v:bindings)run(v,arm);check(hipStreamEndCapture(own.stream,&g));own.graphs.push_back(g);
    std::string label="timing-"+std::to_string(m)+"-"+std::to_string(arm);graph_check(g,own.stream,label.c_str(),bindings,arm);
    hipGraphExec_t e=nullptr;check(hipGraphInstantiate(&e,g,nullptr,nullptr,0));own.execs.push_back(e);chain[arm]=e;
   }
   for(unsigned round=0;round<14;++round){float ms[2]{};
    for(unsigned order=0;order<2;++order){unsigned arm=(round+order)%2;check(hipEventRecord(begin,own.stream));for(unsigned repeat=0;repeat<32;++repeat)check(hipGraphLaunch(chain[arm],own.stream));check(hipEventRecord(end,own.stream));check(hipEventSynchronize(end));check(hipEventElapsedTime(&ms[arm],begin,end));}
    for(unsigned bank=0;bank<3;++bank){auto av=get(ba[bank],blank.size()),bv=get(bb[bank],blank.size());require(!diff(reference[bank],av)&&!diff(reference[bank],bv),"Timed full array differs");record(archive,records++,m,2,refids[bank],{},{},{},av,bv);timed+=2;}
    std::printf("{\"timing_round\":%u,\"m\":%u,\"warmup\":%s,\"first\":%u,\"calls\":96,\"native_ms\":%.9g,\"planar_ms\":%.9g}\n",round,m,round<2?"true":"false",round%2,ms[0],ms[1]);
   }
   for(unsigned bank=0;bank<3;++bank)require(unchanged(bw[bank],sw[bank])&&unchanged(bx[bank],sx[bank])&&unchanged(bp[bank],sp[bank]),"Timed immutable operand changed");
  }
  auto valid=binding(w+G,x+G,packed+MG,b+G,MaxM);put(b,blank);
  auto bad=valid.io;bad.mirror=nullptr;require(lie_qualify_q8_k_planar(&bad,&valid.request,&valid.plan,own.stream)==-1,"Null mirror admitted");++refusals;
  for(unsigned part=0;part<3;++part){bad=valid.io;if(part==0)--bad.mirror_bytes;if(part==1)--bad.input_bytes;if(part==2)--bad.output_bytes;require(lie_qualify_q8_k_planar(&bad,&valid.request,&valid.plan,own.stream)==-1,"Short span admitted");++refusals;}
  for(unsigned rows:{0u,2u,32u}){auto r=valid.request;r.rows=rows;require(lie_qualify_q8_k_planar(&valid.io,&r,&valid.plan,own.stream)==-1,"Wrong rows admitted");++refusals;}
  auto r=valid.request;r.prefill=true;require(lie_qualify_q8_k_planar(&valid.io,&r,&valid.plan,own.stream)==-1,"Prefill admitted");++refusals;
  check(hipStreamSynchronize(own.stream));require(unchanged(b,blank),"Rejected output changed");complete=true;
 }catch(const std::exception &e){std::fprintf(stderr,"Q8 input planar: %s\n",e.what());}
 bool retired=own.close(),closed=gzclose(archive)==Z_OK;
 std::printf("{\"complete\":%s,\"cases\":%u,\"records\":%u,\"graph_replays\":%u,\"packing_cases\":%u,\"refusals\":%u,\"timed_complete_arrays\":%u,\"closed\":%s,\"archive_closed\":%s,\"model_inference\":false}\n",complete?"true":"false",cases,records,graphs,pack_cases,refusals,timed,retired?"true":"false",closed?"true":"false");
 return complete&&cases==13&&records==108&&graphs==3&&pack_cases==5&&refusals==8&&timed==168&&retired&&closed?0:1;
}
