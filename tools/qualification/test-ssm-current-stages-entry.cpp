// SPDX-License-Identifier: MIT
// Execute the actual private168byte enqueue frame with CPU-only HIP stubs.
#include "ssm-current-stages-probe.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <vector>
struct __half {};
using hipStream_t=void *;
struct dim3 {unsigned x,y,z;explicit dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}};
namespace lie::qwen_hip::f16_projection {
template<bool FixedGrid=true>inline constexpr int DenseF16SsmCurrentStagesKernel=FixedGrid?14:11;
inline constexpr int SsmConvBoundaryKernel=12,SsmCurrentClockScaleKernel=13;
struct AttentionProjectionOutput{std::array<uint64_t,9>words;};
static_assert(sizeof(AttentionProjectionOutput)==72);
}
struct Launch{int kernel;dim3 grid,block;void *stream;std::vector<uintptr_t>args;};
static std::vector<Launch>launches;
static unsigned queries,failed_query,frames;
template<class T>static uintptr_t argument(T value){
 if constexpr(std::is_pointer_v<T>)return reinterpret_cast<uintptr_t>(value);
 else if constexpr(std::is_integral_v<T>)return static_cast<uintptr_t>(value);
 else{
  static_assert(std::is_same_v<T,lie::qwen_hip::f16_projection::AttentionProjectionOutput>);
  for(auto word:value.words)assert(word==0);
  ++frames;return 0;
 }
}
template<class...T>static void record(int kernel,dim3 grid,dim3 block,unsigned lds,void*s,T...args){
 assert(lds==0);launches.push_back({kernel,grid,block,s,{argument(args)...}});
}
constexpr int hipSuccess=0;
static int error(){return ++queries==failed_query?1:0;}
#define hipGetLastError error
#define hipLaunchKernelGGL(kernel,grid,block,lds,stream,...) record(kernel,grid,block,lds,stream,__VA_ARGS__)
#include "ssm-current-stages-entry.inc"
#undef hipGetLastError
#undef hipLaunchKernelGGL
int main(){
 const auto ptr=[](uintptr_t v){return reinterpret_cast<void *>(v);};
 const std::array<uintptr_t,7>base{0x100000000ULL,0x200000000ULL,0x300000000ULL,
  0x400000000ULL,0x500000000ULL,0x600000000ULL,0x700000000ULL};
 void *stream=ptr(0x70000000);unsigned valid=0,refused=0,sticky=0;
 for(uint32_t n:{1024u,1025u,1055u,1056u,2047u,2048u,2049u}){
  const auto call=[&](uint32_t m,uint32_t k,uint32_t c,uint32_t t,size_t words){
   return lie_qualify_ssm_current_stages(ptr(base[0]),ptr(base[1]),
    static_cast<float *>(ptr(base[2])),static_cast<float *>(ptr(base[3])),
    static_cast<float *>(ptr(base[4])),static_cast<float *>(ptr(base[5])),
    n,m,k,c,t,stream,static_cast<uint64_t *>(ptr(base[6])),words);
  };
  launches.clear();queries=failed_query=frames=0;
  assert(call(16384,2560,10240,4,LIE_SSM_CURRENT_STAGE_WORDS));
  assert(launches.size()==2 && queries==2 && frames==1);
  const auto&a=launches[0];const auto&b=launches[1];
  assert(a.kernel==(n==2048?14:11) && a.grid.x==(n+127)/128 && a.grid.y==64 && a.grid.z==1);
  assert(a.block.x==256 && a.block.y==1 && a.block.z==1 && a.stream==stream);
  assert((a.args==std::vector<uintptr_t>{base[0],base[1],base[4],n,16384,2560,0,0,0,base[2],base[5],0,base[6]}));
  assert(b.kernel==12 && b.grid.x==40 && b.grid.y==(n+31)/32 && b.grid.z==3);
  assert(b.block.x==256 && b.block.y==1 && b.block.z==1 && b.stream==stream);
  assert((b.args==std::vector<uintptr_t>{base[4],base[2],base[3],base[5],n,10240,16384}));++valid;
  for(unsigned defect=0;defect<5;++defect){
   const auto count=launches.size();const auto q=queries;
   assert(!call(defect==0?13312:16384,defect==1?2048:2560,
    defect==2?10239:10240,defect==3?3:4,
    defect==4?((n+127)/128)*64*8*4-1:LIE_SSM_CURRENT_STAGE_WORDS));
   assert(launches.size()==count && queries==q);++refused;
  }
  for(unsigned failure:{1u,2u}){
   launches.clear();queries=0;failed_query=failure;
   assert(!call(16384,2560,10240,4,LIE_SSM_CURRENT_STAGE_WORDS));
   assert(launches.size()==failure && queries==failure);++sticky;
  }
 }
 for(uint32_t iterations:{65536u,1048576u}){
  launches.clear();queries=failed_query=0;
  assert(lie_qualify_ssm_current_clock(static_cast<uint64_t *>(ptr(base[6])),96,iterations,stream));
  assert(queries==1 && launches.size()==1);
  assert(launches[0].kernel==13 && launches[0].grid.x==1 && launches[0].block.x==32);
  assert((launches[0].args==std::vector<uintptr_t>{base[6],iterations}));
  queries=0;failed_query=1;assert(!lie_qualify_ssm_current_clock(static_cast<uint64_t *>(ptr(base[6])),96,iterations,stream));++sticky;
 }
 std::printf("{\"GPU_used\":false,\"valid_numerical_launches\":%u,\"pre_enqueue_refusals\":%u,\"sticky_failure_checks\":%u,\"candidate_arguments\":13,\"explicit_argument_bytes\":168,\"kernarg_segment_bytes\":168}\n",valid,refused,sticky);
}
