// SPDX-License-Identifier: MIT
// Record the actual private C++ entry;no device address is dereferenced.
#include "../tools/qualification/hc-moe-wave-scale-probe.h"
#include <array>
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <vector>
struct __half{};
using hipStream_t=void*;
struct dim3{unsigned x,y,z;explicit dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}};
namespace lie::qwen_hip::hc{
inline constexpr int HcMoeHalfRegisterEvenKernel=17;
inline constexpr int HcMoeHalfWaveScaleKernel=19;
}
struct Launch{int symbol;dim3 grid,block;void* stream;std::vector<uintptr_t> args;};
static std::vector<Launch> launches;
static unsigned queries,failed_query;
template<class T>static uintptr_t argument(T v){
 if constexpr(std::is_null_pointer_v<T>)return 0;
 else if constexpr(std::is_pointer_v<T>)return reinterpret_cast<uintptr_t>(v);
 else if constexpr(std::is_floating_point_v<T>)return std::bit_cast<uint32_t>(v);
 else return static_cast<uintptr_t>(v);
}
template<class...T>static void record(int k,dim3 g,dim3 b,unsigned lds,void* s,T...args){
 assert(lds==0);launches.push_back({k,g,b,s,{argument(args)...}});
}
constexpr int hipSuccess=0;
static int error(){return ++queries==failed_query?1:0;}
#define hipGetLastError error
#define hipLaunchKernelGGL(kernel,grid,block,lds,stream,...) record(kernel,grid,block,lds,stream,__VA_ARGS__)
#include "../tools/qualification/hc-moe-wave-scale-entry.inc"
#undef hipLaunchKernelGGL
#undef hipGetLastError

int main(){
 unsigned accepted=0,refused=0;
 const auto ptr=[](uintptr_t p){return reinterpret_cast<void*>(p);};
 void* queue=ptr(0x70000000);
 for(unsigned n:{16u,17u,95u,96u,127u,128u,2047u,2048u,2049u,8192u})
 for(unsigned used:{1u,10u,32u})for(unsigned stride:{1u,513u,4096u})
 for(bool candidate:{false,true}) {
  lie_hmn_binding b{};b.rows=n;b.hidden=2560;b.streams=4;b.used=used;b.parts=3;b.gate_stride=stride;
  const size_t bytes[]={size_t(n)*10240*4,size_t(n)*used*2560*2,size_t(n)*used*4,
   size_t(n)*2560*4,((size_t(n)-1)*stride+1)*4,size_t(n)*12*4,10240*4,
   size_t(n)*4*4,size_t(n)*10240*2,4*10240*4,size_t(n)*12*4};
  for(unsigned i=0;i<LIE_HMN_BUFFERS;++i)b.buffer[i]={ptr(0x100000000ULL*(i+1)),bytes[i]};
  auto call=[&](const lie_hmn_binding*p){return lie_qualify_hc_moe_wave_scale(p,candidate,queue);};
  launches.clear();queries=failed_query=0;assert(call(&b));assert(launches.size()==1&&queries==1);
  const auto& l=launches[0];assert(l.symbol==(candidate?19:17));
  assert(l.grid.x==n&&l.grid.y==1&&l.grid.z==1&&l.block.x==256&&l.block.y==1&&l.block.z==1&&l.stream==queue);
  auto address=[&](unsigned i){return reinterpret_cast<uintptr_t>(b.buffer[i].data);};
  assert((l.args==std::vector<uintptr_t>{address(0),address(1),address(2),address(3),address(4),stride,used,address(5),3,address(6),address(7),2560,std::bit_cast<uint32_t>(1.0e-6f),address(8),address(9),address(10)}));++accepted;
  auto reject=[&](const lie_hmn_binding*p){const size_t count=launches.size();const auto q=queries;assert(!call(p));assert(launches.size()==count&&queries==q);++refused;};
  for(unsigned i=0;i<LIE_HMN_BUFFERS;++i){auto bad=b;bad.buffer[i].data=nullptr;reject(&bad);bad=b;bad.buffer[i].bytes--;reject(&bad);bad=b;bad.buffer[i].data=ptr(address(i)+1);reject(&bad);}
  for(unsigned badrow:{0u,15u,8193u}){auto bad=b;bad.rows=badrow;reject(&bad);}
  for(unsigned badused:{0u,33u}){auto bad=b;bad.used=badused;reject(&bad);}
  auto bad=b;bad.hidden=2559;reject(&bad);bad=b;bad.parts=2;reject(&bad);bad=b;bad.gate_stride=0;reject(&bad);reject(nullptr);
  auto alias=b;alias.buffer[LIE_HMN_NEXT]=alias.buffer[LIE_HMN_INJECT];launches.clear();queries=failed_query=0;assert(call(&alias)&&queries==1);assert(launches[0].args[7]==launches[0].args[15]);
  launches.clear();queries=0;failed_query=1;assert(!call(&b)&&queries==1&&launches.size()==1);failed_query=0;
 }
 printf("{\"GPU_used\":false,\"accepted_full_16_argument_entries\":%u,\"pre_enqueue_refusals\":%u,\"in_place_injection_preserved\":true,\"launch_error_preserved\":true}\n",accepted,refused);
}
