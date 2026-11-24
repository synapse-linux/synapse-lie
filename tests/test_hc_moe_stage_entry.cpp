// SPDX-License-Identifier: MIT
// CPU recorder of the actual private entry: no device pointer is dereferenced.
#include "../tools/qualification/hc-moe-stage-probe.h"
#include <bit>
#include <cassert>
#include <cstdio>
#include <type_traits>
#include <vector>
struct __half{};
using hipStream_t=void*;
struct dim3{unsigned x,y,z;explicit dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}};
namespace lie::qwen_hip::hc{
inline constexpr int HcMoeHalfRegisterEvenKernel=17,HcMoeHalfStageKernel=19,HcMoeClockScaleKernel=23;
}
struct Launch{int symbol;dim3 grid,block;void* stream;std::vector<uintptr_t> args;};
static std::vector<Launch> launches;
static unsigned queries,failed_query;
template<class T>static uintptr_t argument(T v){
 if constexpr(std::is_pointer_v<T>)return reinterpret_cast<uintptr_t>(v);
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
#include "../tools/qualification/hc-moe-stage-entry.inc"
#include "../tools/qualification/hc-moe-clock-entry.inc"
#undef hipLaunchKernelGGL
#undef hipGetLastError

int main(){
 unsigned accepted=0,refused=0;
 const auto ptr=[](uintptr_t p){return reinterpret_cast<void*>(p);};
 void* queue=ptr(0x70000000);
 auto* stamps=static_cast<uint64_t*>(ptr(0x7000000000ULL));
 for(unsigned n:{16u,17u,95u,96u,127u,128u,2047u,2048u,2049u})
 for(unsigned used:{1u,10u,32u})for(unsigned stride:{1u,513u,4096u})
 for(bool candidate:{false,true}){
  lie_hmn_binding b{};b.rows=n;b.hidden=2560;b.streams=4;b.used=used;b.parts=3;b.gate_stride=stride;
  const size_t bytes[]={size_t(n)*10240*4,size_t(n)*used*2560*2,size_t(n)*used*4,
   size_t(n)*2560*4,((size_t(n)-1)*stride+1)*4,size_t(n)*12*4,10240*4,
   size_t(n)*4*4,size_t(n)*10240*2,4*10240*4,size_t(n)*12*4};
  for(unsigned i=0;i<LIE_HMN_BUFFERS;++i)b.buffer[i]={ptr(0x100000000ULL*(i+1)),bytes[i]};
  auto call=[&](const lie_hmn_binding*p,uint64_t* s,size_t words){
   return lie_qualify_hc_moe_stages(p,candidate,queue,s,words);
  };
  launches.clear();queries=failed_query=0;
  assert(call(&b,stamps,LIE_HMS_WORDS)&&launches.size()==1&&queries==1);
  const auto& l=launches[0];assert(l.symbol==(candidate?19:17));
  assert(l.grid.x==n&&l.grid.y==1&&l.grid.z==1&&l.block.x==256&&l.block.y==1&&l.block.z==1&&l.stream==queue);
  auto address=[&](unsigned i){return reinterpret_cast<uintptr_t>(b.buffer[i].data);};
  std::vector<uintptr_t> expected={address(0),address(1),address(2),address(3),address(4),stride,used,address(5),3,address(6),address(7),2560,std::bit_cast<uint32_t>(1e-6f),address(8),address(9),address(10)};
  if(candidate)expected.push_back(reinterpret_cast<uintptr_t>(stamps));
  assert(l.args==expected);++accepted;
  auto reject=[&](const lie_hmn_binding*p,uint64_t* s,size_t words){
   const auto count=launches.size();const auto q=queries;
   assert(!call(p,s,words)&&launches.size()==count&&queries==q);++refused;
  };
  reject(nullptr,stamps,LIE_HMS_WORDS);reject(&b,nullptr,LIE_HMS_WORDS);
  reject(&b,reinterpret_cast<uint64_t*>(reinterpret_cast<uintptr_t>(stamps)+1),LIE_HMS_WORDS);
  reject(&b,stamps,size_t(n)*48-1);reject(&b,stamps,LIE_HMS_WORDS+1);
  reject(&b,reinterpret_cast<uint64_t*>(UINTPTR_MAX-7),LIE_HMS_WORDS);
  for(unsigned i=0;i<LIE_HMN_BUFFERS;++i){
   auto bad=b;bad.buffer[i].data=nullptr;reject(&bad,stamps,LIE_HMS_WORDS);
   bad=b;--bad.buffer[i].bytes;reject(&bad,stamps,LIE_HMS_WORDS);
   reject(&b,static_cast<uint64_t*>(b.buffer[i].data),LIE_HMS_WORDS);
  }
  for(unsigned badrow:{0u,15u,2050u,8193u}){
   auto bad=b;bad.rows=badrow;reject(&bad,stamps,LIE_HMS_WORDS);
  }
  auto bad=b;bad.parts=2;reject(&bad,stamps,LIE_HMS_WORDS);
  bad=b;bad.gate_stride=0;reject(&bad,stamps,LIE_HMS_WORDS);
  auto alias=b;alias.buffer[LIE_HMN_NEXT]=alias.buffer[LIE_HMN_INJECT];
  launches.clear();queries=failed_query=0;assert(call(&alias,stamps,LIE_HMS_WORDS));
  assert(launches[0].args[7]==launches[0].args[15]);
  launches.clear();queries=0;failed_query=1;
  assert(!call(&b,stamps,LIE_HMS_WORDS)&&queries==1&&launches.size()==1);failed_query=0;
 }
 unsigned clock_ok=0,clock_refusals=0;
 for(unsigned iterations:{65536u,1048576u}){
  launches.clear();queries=failed_query=0;
  assert(lie_qualify_hc_moe_clock(stamps,96,iterations,queue));
  assert(launches.size()==1&&queries==1);const auto& l=launches[0];
  assert(l.symbol==23&&l.grid.x==1&&l.grid.y==1&&l.grid.z==1&&l.block.x==32&&l.block.y==1&&l.block.z==1&&l.stream==queue);
  assert((l.args==std::vector<uintptr_t>{reinterpret_cast<uintptr_t>(stamps),iterations}));++clock_ok;
 }
 for(unsigned bad=0;bad<7;++bad){
  auto* p=bad==0?nullptr:bad==1?reinterpret_cast<uint64_t*>(uintptr_t(stamps)+1):stamps;
  launches.clear();queries=failed_query=0;
  assert(!lie_qualify_hc_moe_clock(p,bad==2?95:bad==6?97:96,bad==3?0:bad==4?65535:bad==5?1048577:65536,queue));
  assert(launches.empty()&&queries==0);++clock_refusals;
 }
 launches.clear();queries=0;failed_query=1;
 assert(!lie_qualify_hc_moe_clock(stamps,96,65536,queue)&&queries==1&&launches.size()==1);
 std::printf("{\"GPU_used\":false,\"accepted_actual_entries\":%u,\"pre_enqueue_refusals\":%u,\"original_16_arguments_preserved\":true,\"candidate_17th_argument_checked\":true,\"accepted_clock_entries\":%u,\"clock_refusals\":%u}\n",accepted,refused,clock_ok,clock_refusals);
}
