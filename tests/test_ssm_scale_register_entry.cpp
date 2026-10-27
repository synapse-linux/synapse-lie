// SPDX-License-Identifier: MIT
// Record the actual included entry's launches; no HIP runtime or GPU use.
#include "../tools/qualification/ssm-scale-register-probe.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <vector>
struct __half{};
using hipStream_t=void*;
struct dim3{unsigned x,y,z;explicit dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}};
namespace lie::qwen_hip::f16_projection {
template<int M,int N,int K,int WM,int WN>
inline constexpr int DenseF16SsmScaleRegisterKernel=K;
template<int M,int N,int K,int WM,int WN>
inline constexpr int DenseF16SsmCompactScaleKernel=0;
inline constexpr int SsmConvBoundaryKernel=17;
}
struct Launch{int symbol;dim3 grid,block;void* stream;std::vector<uintptr_t> args;};
static std::vector<Launch> launches;
static unsigned queries,failed_query;
template<class T>static uintptr_t argument(T v){
 if constexpr(std::is_null_pointer_v<T>)return 0;
 else if constexpr(std::is_pointer_v<T>)return reinterpret_cast<uintptr_t>(v);
 else return static_cast<uintptr_t>(v);
}
template<class...T>static void record(int k,dim3 g,dim3 b,unsigned lds,void* s,T...args){
 assert(lds==0);launches.push_back({k,g,b,s,{argument(args)...}});
}
constexpr int hipSuccess=0;
static int error(){return ++queries==failed_query?1:0;}
#define hipGetLastError error
#define hipLaunchKernelGGL(kernel,grid,block,lds,stream,...) record(kernel,grid,block,lds,stream,__VA_ARGS__)
#include "../tools/qualification/ssm-scale-register-entry.inc"
#undef hipLaunchKernelGGL
#undef hipGetLastError

int main(){
 const auto ptr=[](uintptr_t p){return reinterpret_cast<void*>(p);};
 const std::array<uintptr_t,6> raw{0x10000000,0x20000000,0x21000000,0x22000000,0x30000000,0x60000000};
 const auto queue=ptr(0x70000000);unsigned valid=0,refused=0;
 for(unsigned bk:{0u,2u,4u})for(uint32_t n:{1024u,1025u,1055u,1056u,2047u,2048u,2049u,8192u}){
  auto call=[&](const std::array<uintptr_t,6>&p,uint32_t rows,uint32_t m,uint32_t k,uint32_t nc,uint32_t taps){
   const auto entry=bk==0?lie_qualify_ssm_compact_scale_lds:bk==2?lie_qualify_ssm_scale_register_bk2:lie_qualify_ssm_scale_register_bk4;
   return entry(ptr(p[0]),ptr(p[1]),static_cast<const float*>(ptr(p[2])),static_cast<const float*>(ptr(p[3])),static_cast<float*>(ptr(p[4])),static_cast<float*>(ptr(p[5])),rows,m,k,nc,taps,queue);
  };
  launches.clear();queries=failed_query=0;assert(call(raw,n,16384,2560,10240,4));
  assert(queries==2&&launches.size()==2);const auto&a=launches[0];const auto&b=launches[1];
  assert(a.symbol==static_cast<int>(bk)&&a.grid.x==(n+127)/128&&a.grid.y==64&&a.grid.z==1);
  assert(a.block.x==256&&a.block.y==1&&a.block.z==1&&a.stream==queue);
  assert((a.args==std::vector<uintptr_t>{raw[0],raw[1],raw[4],n,16384,2560,0,0,0,raw[2],raw[5]}));
  assert(b.symbol==17&&b.grid.x==40&&b.grid.y==(n+31)/32&&b.grid.z==3&&b.block.x==256&&b.stream==queue);
  assert((b.args==std::vector<uintptr_t>{raw[4],raw[2],raw[3],raw[5],n,10240,16384}));++valid;
  auto refuse=[&](const auto&p,uint32_t rows,uint32_t m,uint32_t k,uint32_t nc,uint32_t taps){
   const auto size=launches.size();const auto count=queries;
   assert(!call(p,rows,m,k,nc,taps));assert(size==launches.size()&&count==queries);++refused;
  };
  for(unsigned i=0;i<6;++i){auto p=raw;p[i]=0;refuse(p,n,16384,2560,10240,4);p=raw;++p[i];refuse(p,n,16384,2560,10240,4);}
  refuse(raw,0,16384,2560,10240,4);refuse(raw,1023,16384,2560,10240,4);refuse(raw,8193,16384,2560,10240,4);
  refuse(raw,n,13312,2560,10240,4);refuse(raw,n,16384,2048,10240,4);refuse(raw,n,16384,2560,10239,4);refuse(raw,n,16384,2560,10240,3);
  for(unsigned fail:{1u,2u}){launches.clear();queries=0;failed_query=fail;assert(!call(raw,n,16384,2560,10240,4));assert(launches.size()==fail&&queries==fail);}
  failed_query=0;
 }
 std::printf("{\"GPU_used\":false,\"valid_two_kernel_shapes\":%u,\"pre_enqueue_refusals\":%u,\"sticky_launch_errors_preserved\":true}\n",valid,refused);
}
