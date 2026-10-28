// SPDX-License-Identifier: MIT
// Execute the actual private entry against a recorder; never call HIP or a GPU.
#include "lie/qwen_f16_projection.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <vector>
struct __half{};using hipStream_t=void*;
struct dim3{unsigned x,y,z;explicit dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}};
namespace lie::qwen_hip::f16_projection {
template<class=void>inline constexpr int DenseF16SsmFullTokensKernel=31;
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
template<class...T>static void record(int k,dim3 g,dim3 b,unsigned lds,void*s,T...args){
 assert(lds==0);launches.push_back({k,g,b,s,{argument(args)...}});
}
constexpr int hipSuccess=0;
static int error(){return ++queries==failed_query?1:0;}
#define hipGetLastError error
#define hipLaunchKernelGGL(kernel,grid,block,lds,stream,...) record(kernel,grid,block,lds,stream,__VA_ARGS__)
#include "../kernels/hip/qwen_flash/ssm_full_tokens_entry.inc"
#undef hipLaunchKernelGGL
#undef hipGetLastError
int main(){
 auto ptr=[](uintptr_t p){return reinterpret_cast<void*>(p);};
 const std::array<uintptr_t,6> raw{0x10000000,0x20000000,0x21000000,0x22000000,0x30000000,0x60000000};
 void* queue=ptr(0x70000000);
 auto call=[&](const auto&p,unsigned n,unsigned m,unsigned k,unsigned channels,unsigned taps){
  return lie_hip_qwen_f16_ssm_full_tokens(ptr(p[0]),ptr(p[1]),
    static_cast<const float*>(ptr(p[2])),static_cast<const float*>(ptr(p[3])),
    static_cast<float*>(ptr(p[4])),static_cast<float*>(ptr(p[5])),n,m,k,channels,taps,queue);
 };
 assert(call(raw,2048,16384,2560,10240,4));assert(launches.size()==2&&queries==2);
 auto a=launches[0],b=launches[1];
 assert(a.symbol==31&&a.grid.x==16&&a.grid.y==64&&a.grid.z==1&&a.block.x==256&&a.stream==queue);
 assert((a.args==std::vector<uintptr_t>{raw[0],raw[1],raw[4],2048,16384,2560,0,0,0,raw[2],raw[5]}));
 assert(b.symbol==17&&b.grid.x==40&&b.grid.y==64&&b.grid.z==3&&b.block.x==256&&b.stream==queue);
 assert((b.args==std::vector<uintptr_t>{raw[4],raw[2],raw[3],raw[5],2048,10240,16384}));
 unsigned refused=0;
 auto reject=[&](const auto&p,unsigned n,unsigned m,unsigned k,unsigned channels,unsigned taps){
  const auto size=launches.size();const auto count=queries;
  assert(!call(p,n,m,k,channels,taps)&&size==launches.size()&&count==queries);++refused;
 };
 for(unsigned i=0;i<6;++i){auto p=raw;p[i]=0;reject(p,2048,16384,2560,10240,4);p=raw;++p[i];reject(p,2048,16384,2560,10240,4);}
 for(unsigned n:{0u,1024u,2047u,2049u,8192u,UINT32_MAX})reject(raw,n,16384,2560,10240,4);
 reject(raw,2048,13312,2560,10240,4);reject(raw,2048,16384,2048,10240,4);
 reject(raw,2048,16384,2560,10239,4);reject(raw,2048,16384,2560,10240,3);
 for(unsigned fail:{1u,2u}){launches.clear();queries=0;failed_query=fail;assert(!call(raw,2048,16384,2560,10240,4));assert(launches.size()==fail&&queries==fail);}
 std::printf("{\"GPU_used\":false,\"actual_entry_and_boundary_arguments\":true,\"pre_enqueue_refusals\":%u,\"sticky_launch_errors_preserved\":true}\n",refused);
}
