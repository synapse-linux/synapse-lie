// SPDX-License-Identifier: MIT
// Fixed F16 HC operands; exact parent comparison, not model inference.
#include "lie/hip_qwen_matrix.h"
#include "lie/hip_qwen_activations.h"
#if defined(LIE_HC_DOWN_HALF_ONLY_QUALIFICATION) && LIE_HC_DOWN_HALF_ONLY_QUALIFICATION
#include "hc-down-half-only-probe.h"
#endif
#if defined(LIE_HC_DOWN_TILE_QUALIFICATION) && LIE_HC_DOWN_TILE_QUALIFICATION
#include "hc-down-tile-probe.h"
#endif
#if defined(LIE_HC_DOWN_STAGE_QUALIFICATION) && LIE_HC_DOWN_STAGE_QUALIFICATION
#include "hc-down-stage-probe.h"
#endif
#if defined(LIE_HC_DOWN_TOKENS_QUALIFICATION) && LIE_HC_DOWN_TOKENS_QUALIFICATION
#include "hc-down-tokens-probe.h"
#include "hc-down-stage-probe.h"
#endif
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
#if defined(LIE_HC_DOWN_HALF_ONLY_QUALIFICATION) && LIE_HC_DOWN_HALF_ONLY_QUALIFICATION
#include "hc-down-half-only-graph.hpp"
#endif
#if defined(LIE_HC_DOWN_TOKENS_QUALIFICATION) && LIE_HC_DOWN_TOKENS_QUALIFICATION
#include "hc-down-tokens-graph.hpp"
#endif
#if defined(LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION) && LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION
#include "hc-down-fixed-surface-graph.hpp"
#endif
static uint32_t rng(uint32_t&x){x^=x<<13;x^=x>>17;x^=x<<5;return x;}
template<class T>static void put(T*d,const std::vector<T>&v){check(hipMemcpy(d,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));}
template<class T>static std::vector<T>get(const T*d,size_t n){std::vector<T>v(n);check(hipMemcpy(v.data(),d,n*sizeof(T),hipMemcpyDeviceToHost));return v;}
template<class T>static bool unchanged(const T*d,const std::vector<T>&v){auto x=get(d,v.size());return !std::memcmp(x.data(),v.data(),v.size()*sizeof(T));}
static void bytes(gzFile f,const void*p,size_t n){require(gzwrite(f,p,unsigned(n))==int(n),"Archive write failed");}
static constexpr unsigned G=16,K=10240,M=320,MaxN=2049;
static void record(gzFile f,unsigned id,unsigned n,unsigned kind,unsigned ref,
    const std::vector<uint16_t>&w,const std::vector<uint16_t>&x,
    const std::vector<float>&a,const std::vector<float>&b,
    const std::vector<uint16_t>&ah,const std::vector<uint16_t>&bh){
 #if defined(LIE_HC_DOWN_HALF_ONLY_QUALIFICATION) && LIE_HC_DOWN_HALF_ONLY_QUALIFICATION
 constexpr unsigned flags=2;
#else
 constexpr unsigned flags=1;
#endif
 uint64_t h[8]={id,n,kind,ref,kind==2?0:w.size(),kind==2?0:x.size(),a.size(),flags};bytes(f,h,sizeof(h));
 if(kind!=2){bytes(f,w.data(),w.size()*2);bytes(f,x.data(),x.size()*2);}
 bytes(f,a.data(),a.size()*4);bytes(f,b.data(),b.size()*4);
 bytes(f,ah.data(),ah.size()*2);bytes(f,bh.data(),bh.size()*2);
}
static bool equal(const std::vector<float>&a,const std::vector<float>&b){return a.size()==b.size()&&!std::memcmp(a.data(),b.data(),a.size()*4);}
int main(int argc,char**argv){
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){
#if defined(LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION) && LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION
  std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"hc-down-fixed-surface\",\"private_rows\":2048,\"parent_kernels\":1,\"candidate_kernels\":1,\"performance_assessed\":false}");
#elif defined(LIE_HC_DOWN_HALF_ONLY_QUALIFICATION) && LIE_HC_DOWN_HALF_ONLY_QUALIFICATION
  std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"hc-down-half-only\",\"parent_kernels\":1,\"candidate_kernels\":1,\"performance_assessed\":false}");
#elif defined(LIE_HC_DOWN_TILE_QUALIFICATION) && LIE_HC_DOWN_TILE_QUALIFICATION
  std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"hc-down-tile32x64\",\"parent_kernels\":1,\"candidate_kernels\":1,\"performance_assessed\":false}");
#elif defined(LIE_HC_DOWN_TOKENS_QUALIFICATION) && LIE_HC_DOWN_TOKENS_QUALIFICATION
  std::printf("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"hc-down-tokens64\",\"reference\":\"%s\",\"parent_kernels\":1,\"candidate_kernels\":1,\"performance_assessed\":false}\n",HcTokensReference);
#elif defined(LIE_HC_DOWN_STAGE_QUALIFICATION) && LIE_HC_DOWN_STAGE_QUALIFICATION
  std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"hc-down-stage128\",\"parent_kernels\":1,\"candidate_kernels\":1,\"performance_assessed\":false}");
#elif defined(LIE_QWEN_HC_DOWN_RETIRE_DIAGNOSTIC) && LIE_QWEN_HC_DOWN_RETIRE_DIAGNOSTIC
  std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"hc-down-final-stage-retirement\",\"parent_kernels\":1,\"candidate_kernels\":1,\"performance_assessed\":false}");
#else
  std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"hc-down-silu-half\",\"performance_assessed\":false}");
#endif
  return 0;
 }
 if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
 int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;
 gzFile archive=gzdopen(fd,"wb1");if(!archive){close(fd);return 2;}
 Owned own;unsigned cases=0,records=0,refusals=0,graphs=0,timed=0;bool complete=false;
 try{
  hipDeviceProp_t device{};check(hipGetDeviceProperties(&device,0));
  require(!std::strncmp(device.gcnArchName,"gfx1151",7)&&device.warpSize==32,"Unexpected target");
#if defined(LIE_HC_DOWN_HALF_ONLY_QUALIFICATION) && LIE_HC_DOWN_HALF_ONLY_QUALIFICATION
  bytes(archive,"LIEHCH01",8);
#else
  bytes(archive,"LIEHCX01",8);
#endif
  check(hipStreamCreateWithFlags(&own.stream,hipStreamNonBlocking));
  auto*w=own.take<uint16_t>(size_t(M)*K+2*G);auto*x=own.take<uint16_t>(size_t(MaxN)*K+2*G);
  auto*a=own.take<float>(size_t(MaxN)*M+2*G);auto*b=own.take<float>(size_t(MaxN)*M+2*G);
  auto*ah=own.take<uint16_t>(size_t(MaxN)*M+2*G);auto*bh=own.take<uint16_t>(size_t(MaxN)*M+2*G);
  std::vector<uint16_t>blank_half(size_t(MaxN)*M+2*G,0x7e55);
  std::vector<uint16_t>hw,hx;std::vector<float>blank(size_t(MaxN)*M+2*G,-83.125f);
  auto prepare=[&](unsigned n,unsigned pattern,unsigned salt){
   hw.resize(size_t(M)*K+2*G);hx.resize(size_t(n)*K+2*G);uint32_t seed=0x17627d3u+salt*317;
   for(auto* v:{&hw,&hx})for(auto&h:*v){auto q=rng(seed);h=uint16_t((q&0x8000)|((7+q%8)<<10)|(q&1023));
    if(pattern==1)h=uint16_t((q&1)?0x3c00:0xbc00);if(pattern==2)h=0;if(pattern==3)h=uint16_t((q&0x8000)|(1+q%1023));}
   put(w,hw);put(x,hx);
  };
  auto binding=[&](const uint16_t*ww,const uint16_t*xx,float*yy,uint16_t*hh,unsigned n){
   return lie_qwen_hc_down_chain_bindings{ww,xx,yy,hh,size_t(M)*K*2,
     size_t(n)*K*2,size_t(n)*M*4,size_t(n)*M*2,n,M,K,4};
  };
  auto run=[&](const uint16_t*ww,const uint16_t*xx,float*yy,uint16_t*hh,unsigned n,bool fused){
#if defined(LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION) && LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION
   auto b=binding(ww,xx,yy,hh,n);
   require(fused&&n==2048?lie_hip_qwen_hc_down_fixed_surface(&b,own.stream)
                         :lie_hip_qwen_hc_down_silu_half(&b,own.stream),
           "Fixed-caller or generic fallback comparison refused");
#elif defined(LIE_HC_DOWN_HALF_ONLY_QUALIFICATION) && LIE_HC_DOWN_HALF_ONLY_QUALIFICATION
   auto b=binding(ww,xx,yy,hh,n);
   require(fused?lie_qualify_hc_down_half_only(&b,own.stream):lie_hip_qwen_hc_down_silu_half(&b,own.stream),"Half-only comparison refused");
#elif defined(LIE_HC_DOWN_TILE_QUALIFICATION) && LIE_HC_DOWN_TILE_QUALIFICATION
   auto b=binding(ww,xx,yy,hh,n);
   require(fused ? lie_qualify_hc_down_tile32x64(&b,own.stream)
                 : lie_hip_qwen_hc_down_silu_half(&b,own.stream),
           "HC down tile comparison refused");
#elif defined(LIE_HC_DOWN_TOKENS_QUALIFICATION) && LIE_HC_DOWN_TOKENS_QUALIFICATION
   auto b=binding(ww,xx,yy,hh,n);
#if defined(LIE_HC_DOWN_TOKENS_MATCHED) && LIE_HC_DOWN_TOKENS_MATCHED
   const bool ok=fused?lie_qualify_hc_down_tokens64(&b,own.stream):lie_qualify_hc_down_stage128(&b,own.stream);
#else
   const bool ok=fused?lie_qualify_hc_down_tokens64(&b,own.stream):lie_hip_qwen_hc_down_silu_half(&b,own.stream);
#endif
   require(ok,"HC down token-width comparison refused");
#elif defined(LIE_HC_DOWN_STAGE_QUALIFICATION) && LIE_HC_DOWN_STAGE_QUALIFICATION
   auto b=binding(ww,xx,yy,hh,n);
   require(fused ? lie_qualify_hc_down_stage128(&b,own.stream)
                 : lie_hip_qwen_hc_down_silu_half(&b,own.stream),
           "HC down stage comparison refused");
#elif defined(LIE_QWEN_HC_DOWN_RETIRE_DIAGNOSTIC) && LIE_QWEN_HC_DOWN_RETIRE_DIAGNOSTIC
   auto b=binding(ww,xx,yy,hh,n);
   require(fused ? lie_hip_qwen_hc_down_silu_half_retired(&b,own.stream)
                 : lie_hip_qwen_hc_down_silu_half(&b,own.stream),
           "HC down final-stage comparison refused");
#else
   if(fused){auto b=binding(ww,xx,yy,hh,n);require(lie_hip_qwen_hc_down_silu_half(&b,own.stream),"Fused chain refused");}
   else{
    require(lie_hip_qwen_hc_down_bk256_f16(ww,xx,yy,n,M,K,own.stream),"Parent down refused");
    require(lie_hip_qwen_silu_scale(yy,0.25f,size_t(n)*M,own.stream),"Parent SiLU refused");
    require(lie_hip_qwen_narrow(yy,hh,1,size_t(n)*M,own.stream),"Parent narrow refused");
    check(hipGetLastError());
   }
#endif
  };
  auto poison=[&]{put(a,blank);put(b,blank);put(ah,blank_half);put(bh,blank_half);};
  auto launch=[&](unsigned n){run(w+G,x+G,a+G,ah+G,n,false);run(w+G,x+G,b+G,bh+G,n,true);};
  auto verify=[&](unsigned n,bool graph){
   auto av=get(a,blank.size()),bv=get(b,blank.size());
   auto hav=get(ah,blank_half.size()),hbv=get(bh,blank_half.size());
   // Preserve the complete failing case too, before any exactness assertion.
   record(archive,records++,n,0,0,hw,hx,av,bv,hav,hbv);
#if defined(LIE_HC_DOWN_HALF_ONLY_QUALIFICATION) && LIE_HC_DOWN_HALF_ONLY_QUALIFICATION
   require(equal(bv,blank),"Half-only candidate wrote activated F32");
#else
   require(equal(av,bv),"Complete parent/candidate F32 arrays differ");
#endif
   if(hav!=hbv)for(size_t i=0,shown=0;i<hav.size()&&shown<8;++i)if(hav[i]!=hbv[i]){
     std::fprintf(stderr,"Half difference index=%zu parent=0x%04x candidate=0x%04x\n",i,unsigned(hav[i]),unsigned(hbv[i]));++shown;
   }
   require(hav==hbv,"Complete parent/candidate half arrays differ");
   for(size_t i=0;i<hav.size();++i)if(i<G||i>=G+size_t(n)*M)require(hav[i]==0x7e55,"Half guard/inactive write");else require((hav[i]&0x7c00)!=0x7c00,"Nonfinite/unwritten half output");
   for(size_t i=0;i<av.size();++i)if(i<G||i>=G+size_t(n)*M)require(av[i]==blank[i],"Guard/inactive write");else require(std::isfinite(av[i])&&av[i]!=blank[i],"Nonfinite/unwritten output");
   require(unchanged(w,hw)&&unchanged(x,hx),"Immutable input modified");
#if defined(LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION) && LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION
   std::printf("{\"case\":%u,\"rows\":%u,\"graph\":%s,\"exact_bits\":true,\"guards\":true,\"inputs_unchanged\":true,\"private_candidate\":%s}\n",cases++,n,graph?"true":"false",n==2048?"true":"false");
#else
   std::printf("{\"case\":%u,\"rows\":%u,\"graph\":%s,\"exact_bits\":true,\"guards\":true,\"inputs_unchanged\":true}\n",cases++,n,graph?"true":"false");
#endif
  };
  unsigned salt=0;
  for(unsigned n:{96u,97u,127u,128u,1023u,1024u,2047u,2048u,2049u}){prepare(n,0,salt++);poison();launch(n);check(hipStreamSynchronize(own.stream));verify(n,false);}
#if defined(LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION) && LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION
  constexpr unsigned pattern_rows=2048;
#else
  constexpr unsigned pattern_rows=96;
#endif
  for(unsigned pattern=1;pattern<=3;++pattern){prepare(pattern_rows,pattern,salt++);poison();launch(pattern_rows);check(hipStreamSynchronize(own.stream));verify(pattern_rows,false);}
  prepare(2048,0,salt++);hipGraph_t g=nullptr;check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));launch(2048);
  check(hipStreamEndCapture(own.stream,&g));own.graphs.push_back(g);
  size_t nodes_count=0;check(hipGraphGetNodes(g,nullptr,&nodes_count));
#if (defined(LIE_HC_DOWN_HALF_ONLY_QUALIFICATION) && LIE_HC_DOWN_HALF_ONLY_QUALIFICATION) || (defined(LIE_HC_DOWN_TILE_QUALIFICATION) && LIE_HC_DOWN_TILE_QUALIFICATION) || (defined(LIE_HC_DOWN_STAGE_QUALIFICATION) && LIE_HC_DOWN_STAGE_QUALIFICATION) || (defined(LIE_HC_DOWN_TOKENS_QUALIFICATION) && LIE_HC_DOWN_TOKENS_QUALIFICATION) || (defined(LIE_QWEN_HC_DOWN_RETIRE_DIAGNOSTIC) && LIE_QWEN_HC_DOWN_RETIRE_DIAGNOSTIC) || (defined(LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION) && LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION)
  constexpr unsigned parent_kernels=1;
#else
  constexpr unsigned parent_kernels=3;
#endif
  require(nodes_count==parent_kernels+1,"Wrong complete comparison graph");
  std::vector<hipGraphNode_t> nodes(nodes_count);check(hipGraphGetNodes(g,nodes.data(),&nodes_count));
#if defined(LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION) && LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION
  hc_fixed_graph_check(g,own.stream,"changed",{binding(w+G,x+G,a+G,ah+G,2048),binding(w+G,x+G,b+G,bh+G,2048)});
#elif defined(LIE_HC_DOWN_HALF_ONLY_QUALIFICATION) && LIE_HC_DOWN_HALF_ONLY_QUALIFICATION
  hc_half_graph_check(g,own.stream,"changed",{binding(w+G,x+G,a+G,ah+G,2048),binding(w+G,x+G,b+G,bh+G,2048)});
#elif defined(LIE_HC_DOWN_TOKENS_QUALIFICATION) && LIE_HC_DOWN_TOKENS_QUALIFICATION
  hc_tokens_graph_check(g,own.stream,"changed",{binding(w+G,x+G,a+G,ah+G,2048),binding(w+G,x+G,b+G,bh+G,2048)});
#else
  unsigned projections=0,elementwise=0;void* functions[2]{};
#if defined(LIE_HC_DOWN_TILE_QUALIFICATION) && LIE_HC_DOWN_TILE_QUALIFICATION
  unsigned native_grid=0,candidate_grid=0;
  for(auto node:nodes){
   hipGraphNodeType type{};check(hipGraphNodeGetType(node,&type));require(type==hipGraphNodeTypeKernel,"Nonkernel node");
   hipKernelNodeParams p{};check(hipGraphKernelNodeGetParams(node,&p));
   require(p.blockDim.x==256&&p.blockDim.y==1&&p.blockDim.z==1&&p.gridDim.z==1,"Wrong tile block");
   if(p.gridDim.x==5&&p.gridDim.y==64)++native_grid;
   else if(p.gridDim.x==10&&p.gridDim.y==32)++candidate_grid;
   else require(false,"Wrong tile grid");
   require(projections<2,"Extra tile projection");functions[projections++]=p.func;
  }
  require(native_grid==1&&candidate_grid==1,"Tile geometry not selected");
#else
  for(auto node:nodes){hipGraphNodeType type{};check(hipGraphNodeGetType(node,&type));require(type==hipGraphNodeTypeKernel,"Nonkernel node");hipKernelNodeParams p{};check(hipGraphKernelNodeGetParams(node,&p));require(p.blockDim.x==256&&p.blockDim.y==1&&p.blockDim.z==1,"Wrong block");if(p.gridDim.x==5&&p.gridDim.y==64&&p.gridDim.z==1){require(projections<2,"Extra projection");functions[projections++]=p.func;}else{require(p.gridDim.x==2560&&p.gridDim.y==1&&p.gridDim.z==1,"Wrong elementwise grid");++elementwise;}}
#endif
  require(projections==2&&elementwise==parent_kernels-1&&functions[0]!=functions[1],"Wrong chain entries");
#endif
  std::printf("{\"dispatch_graph\":true,\"parent_kernels\":%u,\"candidate_kernels\":1,\"distinct_projection_functions\":2}\n",parent_kernels);
  hipGraphExec_t e=nullptr;check(hipGraphInstantiate(&e,g,nullptr,nullptr,0));own.execs.push_back(e);
  for(unsigned replay=0;replay<3;++replay){
   uint32_t seed=0x784dc3u+replay;for(auto&v:hx){auto q=rng(seed);v=uint16_t((q&0x8000)|((8+q%6)<<10)|(q&1023));}put(x,hx);
   poison();check(hipGraphLaunch(e,own.stream));check(hipStreamSynchronize(own.stream));verify(2048,true);++graphs;
  }
  auto refuse=[&](lie_qwen_hc_down_chain_bindings v){
#if defined(LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION) && LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION
   require(!lie_hip_qwen_hc_down_fixed_surface(&v,own.stream),"Invalid fixed-caller binding admitted");
#elif defined(LIE_HC_DOWN_HALF_ONLY_QUALIFICATION) && LIE_HC_DOWN_HALF_ONLY_QUALIFICATION
   require(!lie_qualify_hc_down_half_only(&v,own.stream),"Invalid half-only binding admitted");
#elif defined(LIE_HC_DOWN_TILE_QUALIFICATION) && LIE_HC_DOWN_TILE_QUALIFICATION
   require(!lie_qualify_hc_down_tile32x64(&v,own.stream),"Invalid tile binding admitted");
#elif defined(LIE_HC_DOWN_TOKENS_QUALIFICATION) && LIE_HC_DOWN_TOKENS_QUALIFICATION
   require(!lie_qualify_hc_down_tokens64(&v,own.stream),"Invalid token-width binding admitted");
#elif defined(LIE_HC_DOWN_STAGE_QUALIFICATION) && LIE_HC_DOWN_STAGE_QUALIFICATION
   require(!lie_qualify_hc_down_stage128(&v,own.stream),"Invalid stage binding admitted");
#elif defined(LIE_QWEN_HC_DOWN_RETIRE_DIAGNOSTIC) && LIE_QWEN_HC_DOWN_RETIRE_DIAGNOSTIC
   require(!lie_hip_qwen_hc_down_silu_half_retired(&v,own.stream),"Invalid retired chain binding admitted");
#else
   require(!lie_hip_qwen_hc_down_silu_half(&v,own.stream),"Invalid chain binding admitted");
#endif
   ++refusals;
  };
  poison();const auto valid=binding(w+G,x+G,b+G,bh+G,2048);
  auto v=valid;v.weights=nullptr;refuse(v);v=valid;v.input=nullptr;refuse(v);v=valid;v.activated=nullptr;refuse(v);v=valid;v.half=nullptr;refuse(v);
  v=valid;v.weight_bytes--;refuse(v);v=valid;v.input_bytes--;refuse(v);v=valid;v.activated_bytes--;refuse(v);v=valid;v.half_bytes--;refuse(v);
  for(unsigned n:{0u,1u,95u,8193u}){v=valid;v.rows=n;refuse(v);}
#if defined(LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION) && LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION
  for(unsigned n:{96u,97u,127u,128u,1023u,1024u,2047u,2049u,8192u}){v=valid;v.rows=n;refuse(v);}
#endif
  v=valid;v.m=319;refuse(v);v=valid;v.k=10208;refuse(v);v=valid;v.streams=3;refuse(v);
  v=valid;v.half=v.activated;refuse(v);v=valid;v.input=v.weights;refuse(v);
  v=valid;v.weights=reinterpret_cast<const char*>(w+G)+2;refuse(v);
  check(hipStreamSynchronize(own.stream));require(unchanged(b,blank)&&unchanged(bh,blank_half),"Rejected binding wrote output");
  std::array<uint16_t*,3>bw,bx;std::array<float*,3>ba,bb;std::array<uint16_t*,3>bha,bhb;
  std::array<std::vector<uint16_t>,3>reference_half;
  std::array<std::vector<uint16_t>,3>sw,sx;std::array<std::vector<float>,3>reference;std::array<unsigned,3>refids;
  for(unsigned bank=0;bank<3;++bank){
   prepare(2048,0,bank+37);sw[bank]=hw;sx[bank]=hx;
   bw[bank]=own.take<uint16_t>(hw.size());bx[bank]=own.take<uint16_t>(hx.size());ba[bank]=own.take<float>(blank.size());bb[bank]=own.take<float>(blank.size());
   put(bw[bank],hw);put(bx[bank],hx);put(ba[bank],blank);put(bb[bank],blank);
   bha[bank]=own.take<uint16_t>(blank_half.size());bhb[bank]=own.take<uint16_t>(blank_half.size());put(bha[bank],blank_half);put(bhb[bank],blank_half);
   run(bw[bank]+G,bx[bank]+G,ba[bank]+G,bha[bank]+G,2048,false);run(bw[bank]+G,bx[bank]+G,bb[bank]+G,bhb[bank]+G,2048,true);check(hipStreamSynchronize(own.stream));
   reference[bank]=get(ba[bank],blank.size());auto out=get(bb[bank],blank.size());
#if defined(LIE_HC_DOWN_HALF_ONLY_QUALIFICATION) && LIE_HC_DOWN_HALF_ONLY_QUALIFICATION
   require(equal(out,blank),"Half-only timing reference wrote F32");
#else
   require(equal(reference[bank],out),"Timing reference differs");
#endif
   reference_half[bank]=get(bha[bank],blank_half.size());auto hout=get(bhb[bank],blank_half.size());require(hout==reference_half[bank],"Half timing reference differs");
   refids[bank]=records;record(archive,records++,2048,1,bank,hw,hx,reference[bank],out,reference_half[bank],hout);
  }
  std::array<hipGraphExec_t,2>chain;
  for(unsigned mode=0;mode<2;++mode){
   hipGraph_t graph=nullptr;check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));
   for(unsigned bank=0;bank<3;++bank)run(bw[bank]+G,bx[bank]+G,(mode?bb[bank]:ba[bank])+G,(mode?bhb[bank]:bha[bank])+G,2048,mode!=0);
   check(hipStreamEndCapture(own.stream,&graph));own.graphs.push_back(graph);
#if defined(LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION) && LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION
   std::vector<lie_qwen_hc_down_chain_bindings>bindings;
   for(unsigned bank=0;bank<3;++bank)bindings.push_back(binding(bw[bank]+G,bx[bank]+G,(mode?bb[bank]:ba[bank])+G,(mode?bhb[bank]:bha[bank])+G,2048));
   const std::string label="timing-"+std::to_string(mode);
   hc_fixed_graph_check(graph,own.stream,label.c_str(),bindings,int(mode));
#elif defined(LIE_HC_DOWN_HALF_ONLY_QUALIFICATION) && LIE_HC_DOWN_HALF_ONLY_QUALIFICATION
   std::vector<lie_qwen_hc_down_chain_bindings>bindings;
   for(unsigned bank=0;bank<3;++bank)bindings.push_back(binding(bw[bank]+G,bx[bank]+G,(mode?bb[bank]:ba[bank])+G,(mode?bhb[bank]:bha[bank])+G,2048));
   const std::string label="timing-"+std::to_string(mode);
   hc_half_graph_check(graph,own.stream,label.c_str(),bindings,int(mode));
#elif defined(LIE_HC_DOWN_TOKENS_QUALIFICATION) && LIE_HC_DOWN_TOKENS_QUALIFICATION
   std::vector<lie_qwen_hc_down_chain_bindings>bindings;
   for(unsigned bank=0;bank<3;++bank)bindings.push_back(binding(bw[bank]+G,bx[bank]+G,(mode?bb[bank]:ba[bank])+G,(mode?bhb[bank]:bha[bank])+G,2048));
   const std::string label="timing-"+std::to_string(mode);
   hc_tokens_graph_check(graph,own.stream,label.c_str(),bindings,int(mode));
#endif
   hipGraphExec_t exec=nullptr;check(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));own.execs.push_back(exec);chain[mode]=exec;
  }
  hipEvent_t begin=nullptr,end=nullptr;check(hipEventCreate(&begin));check(hipEventCreate(&end));own.events.push_back(begin);own.events.push_back(end);
  for(unsigned round=0;round<14;++round){float ms[2]{};
   for(unsigned order=0;order<2;++order){unsigned mode=(round+order)%2;
    check(hipEventRecord(begin,own.stream));for(unsigned repeat=0;repeat<16;++repeat)check(hipGraphLaunch(chain[mode],own.stream));
    check(hipEventRecord(end,own.stream));check(hipEventSynchronize(end));check(hipEventElapsedTime(&ms[mode],begin,end));
   }
   for(unsigned bank=0;bank<3;++bank){auto av=get(ba[bank],blank.size()),bv=get(bb[bank],blank.size());
#if defined(LIE_HC_DOWN_HALF_ONLY_QUALIFICATION) && LIE_HC_DOWN_HALF_ONLY_QUALIFICATION
    require(equal(reference[bank],av)&&equal(blank,bv),"Timed parent changed or half-only F32 publication");
#else
    require(equal(reference[bank],av)&&equal(reference[bank],bv),"Timed complete arrays differ");
#endif
    auto hav=get(bha[bank],blank_half.size()),hbv=get(bhb[bank],blank_half.size());require(hav==reference_half[bank]&&hbv==reference_half[bank],"Timed half arrays differ");
    record(archive,records++,2048,2,refids[bank],{}, {},av,bv,hav,hbv);timed+=4;
   }
   std::printf("{\"timing_round\":%u,\"warmup\":%s,\"first\":%u,\"calls\":48,\"parent_ms\":%.9g,\"fused_ms\":%.9g}\n",round,round<2?"true":"false",round%2,ms[0],ms[1]);
  }
  for(unsigned bank=0;bank<3;++bank)require(unchanged(bw[bank],sw[bank])&&unchanged(bx[bank],sx[bank]),"Timing operand modified");
  complete=true;
 }catch(const std::exception&e){std::fprintf(stderr,"HC down chain: %s\n",e.what());}
 bool retired=own.close();bool closed=gzclose(archive)==Z_OK;
 std::printf("{\"complete\":%s,\"cases\":%u,\"records\":%u,\"graph_replays\":%u,\"refusals\":%u,\"timed_complete_arrays\":%u,\"closed\":%s,\"archive_closed\":%s,\"performance_assessed\":true}\n",complete?"true":"false",cases,records,graphs,refusals,timed,retired?"true":"false",closed?"true":"false");
#if defined(LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION) && LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION
 constexpr unsigned expected_refusals=27;
#else
 constexpr unsigned expected_refusals=18;
#endif
 return complete&&cases==15&&records==60&&graphs==3&&refusals==expected_refusals&&timed==168&&retired&&closed?0:1;
}
