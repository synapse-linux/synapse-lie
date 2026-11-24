// SPDX-License-Identifier: MIT
// Exercise the actual private entry with an enqueue recorder;no device math.
#include "../tools/qualification/hc-down-reuse-map.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>
struct __half{};
using hipStream_t=void*;
struct dim3 { unsigned x,y,z;explicit dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };
namespace lie::qwen_hip::hc_down {
inline constexpr int HcDownFixedSurfaceKernel=17;
template<int BM,int BN,int WTM,int WTN,int BK>
inline constexpr int HcDownReuseKernel=BM==160?37:31;
}
struct Launch {int symbol;dim3 grid,block;void* stream;std::array<const void*,4> args;};
static std::vector<Launch> launches;
static unsigned queries;static bool failed;
template<class A,class B,class C,class D>
static void record(int symbol,dim3 grid,dim3 block,unsigned lds,void* stream,A a,B b,C c,D d){
 assert(lds==0);launches.push_back({symbol,grid,block,stream,{a,b,c,d}});
}
static int error(){++queries;return failed?1:0;}
constexpr int hipSuccess=0;
#define hipGetLastError error
#define hipLaunchKernelGGL(kernel,grid,block,lds,stream,...) record(kernel,grid,block,lds,stream,__VA_ARGS__)
#include "../tools/qualification/hc-down-reuse-entry.inc"
#undef hipLaunchKernelGGL
#undef hipGetLastError
int main(){
 unsigned accepted=0,refused=0;
 const auto ptr=[](uintptr_t n){return reinterpret_cast<void*>(n);};
 lie_qwen_hc_down_chain_bindings b{ptr(0x100000000),ptr(0x200000000),
  static_cast<float*>(ptr(0x300000000)),ptr(0x400000000),320*10240*2,
  2048*10240*2,2048*320*4,2048*320*2,2048,320,10240,4};
 void* stream=ptr(0x70000000);
 for(unsigned variant=0;variant<LIE_HCD_VARIANTS;++variant){
  lie_hcd_reuse_plan p{};assert(lie_hcd_reuse_plan_make(&b,variant,&p));
  assert(p.bm==(variant==2?160u:64u)&&p.bn==(variant==2?64u:32u));
  assert(p.bk==(variant?128u:256u)&&p.wtm==(variant==2?80u:16u)&&p.wtn==16);
  assert(p.lds_bytes==(variant==0?50688u:variant==1?26112u:60928u));
  launches.clear();queries=0;failed=false;
  assert(lie_qualify_hc_down_reuse(&b,variant,stream));assert(launches.size()==1&&queries==1);++accepted;
  const auto& l=launches[0];assert(l.symbol==(variant==0?17:variant==1?31:37));
  assert(l.grid.x==(variant==2?2u:5u)&&l.grid.y==(variant==2?32u:64u)&&l.grid.z==1);
  assert(l.block.x==256&&l.block.y==1&&l.block.z==1&&l.stream==stream);
  assert((l.args==std::array<const void*,4>{b.weights,b.input,b.activated,b.half}));
  auto reject=[&](const lie_qwen_hc_down_chain_bindings* bad,unsigned mode){
   const auto n=launches.size();const auto q=queries;
   assert(!lie_qualify_hc_down_reuse(bad,mode,stream));assert(launches.size()==n&&queries==q);++refused;
  };
  reject(nullptr,variant);
  for(unsigned n:{0u,96u,2047u,2049u,8192u,UINT32_MAX}){auto bad=b;bad.rows=n;reject(&bad,variant);}
  for(unsigned n:{0u,319u,321u}){auto bad=b;bad.m=n;reject(&bad,variant);}
  for(unsigned n:{0u,10239u,10241u}){auto bad=b;bad.k=n;reject(&bad,variant);}
  for(unsigned n:{0u,3u,5u}){auto bad=b;bad.streams=n;reject(&bad,variant);}
  for(unsigned mode:{3u,4u,UINT32_MAX})reject(&b,mode);
  for(unsigned slot=0;slot<4;++slot){
   auto bad=b;
   if(slot==0)bad.weights=nullptr;
   if(slot==1)bad.input=nullptr;
   if(slot==2)bad.activated=nullptr;
   if(slot==3)bad.half=nullptr;
   reject(&bad,variant);bad=b;
   if(slot==0)--bad.weight_bytes;
   if(slot==1)--bad.input_bytes;
   if(slot==2)--bad.activated_bytes;
   if(slot==3)--bad.half_bytes;
   reject(&bad,variant);bad=b;
   if(slot==0)bad.weights=ptr(0x100000001);
   if(slot==1)bad.input=ptr(0x200000001);
   if(slot==2)bad.activated=static_cast<float*>(ptr(0x300000001));
   if(slot==3)bad.half=ptr(0x400000001);
   reject(&bad,variant);
  }
  auto bad=b;bad.input=bad.weights;reject(&bad,variant);
  bad=b;bad.half=bad.activated;reject(&bad,variant);
  queries=0;failed=true;assert(!lie_qualify_hc_down_reuse(&b,variant,stream)&&queries==1);failed=false;
 }
 std::printf("{\"GPU_used\":false,\"actual_four_argument_entries\":%u,\"pre_enqueue_refusals\":%u,\"launch_error_preserved\":true}\n",accepted,refused);
}
