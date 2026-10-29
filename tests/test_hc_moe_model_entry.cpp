// SPDX-License-Identifier: MIT
// Execute the actual model entry against an enqueue recorder, never a device.
#include "lie/qwen_hc_moe_next.h"
#include <bit>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>
struct __half{};
using hipStream_t=void*;
struct dim3{unsigned x,y,z;explicit dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}};
enum {HcMoeHalfNextInjectKernel=17,HcMoeHalfRegisterEvenKernel=19,HcMoeHalfIssueFenceKernel=23,HcMoeBalancedPrepareKernel=29};
struct Launch{int symbol;dim3 grid,block;void* stream;std::vector<uintptr_t> args;};
static std::vector<Launch> launches;
template<class T>static uintptr_t argument(T value){
 if constexpr(std::is_pointer_v<T>)return reinterpret_cast<uintptr_t>(value);
 else if constexpr(std::is_floating_point_v<T>)return std::bit_cast<uint32_t>(value);
 else return static_cast<uintptr_t>(value);
}
template<class...T>static void record(int kernel,dim3 grid,dim3 block,unsigned lds,void* stream,T...args){
 assert(lds==0);launches.push_back({kernel,grid,block,stream,{argument(args)...}});
}
#define hipLaunchKernelGGL(kernel,grid,block,lds,stream,...) record(kernel,grid,block,lds,stream,__VA_ARGS__)
#include "../kernels/hip/qwen_flash/hc_moe_model_entry.inc"
#undef hipLaunchKernelGGL
int main(){
 const char* setting=std::getenv("LIE_DIAG_HC_MOE_ISSUE_FENCE");
 const bool expected_issue=LIE_QWEN_HC_MOE_ISSUE_FENCE_ENABLED||
     (LIE_QWEN_HC_MOE_ISSUE_FENCE_MODEL_DIAGNOSTIC&&
      (!setting||std::strcmp(setting,"1")==0));
#if defined(LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC) && LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC
 const char* balanced_setting=std::getenv("LIE_DIAG_HC_MOE_BALANCED");
 const bool expected_balanced=!balanced_setting||std::strcmp(balanced_setting,"1")==0;
#else
 const bool expected_balanced=false;
#endif
 auto ptr=[](uintptr_t at){return reinterpret_cast<void*>(at);};
 lie_qwen_hc_moe_next_binding b{};b.rows=2048;b.hidden=2560;b.streams=4;
 b.used=10;b.parts=3;b.gate_stride=513;
 const size_t bytes[]={size_t(2048)*10240*4,size_t(2048)*10*2560*2,size_t(2048)*10*4,
  size_t(2048)*2560*4,((size_t(2048)-1)*513+1)*4,size_t(2048)*12*4,10240*4,
  size_t(2048)*4*4,size_t(2048)*10240*2,4*10240*4,size_t(2048)*12*4};
 for(unsigned i=0;i<LIE_QWEN_HMN_BUFFERS;++i)b.buffer[i]={ptr(0x100000000ULL*(i+1)),bytes[i]};
 auto at=[&](unsigned i){return reinterpret_cast<uintptr_t>(b.buffer[i].data);};
 void* stream=ptr(0x50000000);const float eps=1e-6f;
 assert(lie_hip_qwen_hc_moe_register_even(&b,eps,stream));assert(launches.size()==1);
 const auto& l=launches[0];
 assert(l.symbol==(expected_balanced?29:expected_issue?23:19));
 assert(l.grid.x==2048&&l.grid.y==1&&l.grid.z==1&&l.block.x==256&&l.block.y==1&&l.block.z==1&&l.stream==stream);
 assert((l.args==std::vector<uintptr_t>{at(0),at(1),at(2),at(3),at(4),513,10,at(5),3,at(6),at(7),2560,std::bit_cast<uint32_t>(eps),at(8),at(9),at(10)}));
 const int original_symbol=l.symbol;
 // Process-static policy cannot silently change after an environment edit.
 assert(setenv("LIE_DIAG_HC_MOE_ISSUE_FENCE",expected_issue?"0":"1",1)==0);
 assert(setenv("LIE_DIAG_HC_MOE_BALANCED",expected_balanced?"0":"1",1)==0);
 assert(lie_hip_qwen_hc_moe_register_even(&b,eps,stream));
 assert(launches.back().symbol==original_symbol);
 unsigned refusals=0;
 auto reject=[&](const lie_qwen_hc_moe_next_binding* bad,float e){
  const auto count=launches.size();assert(!lie_hip_qwen_hc_moe_register_even(bad,e,stream)&&launches.size()==count);++refusals;
 };
 reject(nullptr,eps);
 for(unsigned rows:{0u,16u,2047u,2049u,8192u,UINT32_MAX}){auto bad=b;bad.rows=rows;reject(&bad,eps);}
 for(unsigned i=0;i<LIE_QWEN_HMN_BUFFERS;++i){
  auto bad=b;bad.buffer[i].data=nullptr;reject(&bad,eps);
  bad=b;--bad.buffer[i].bytes;reject(&bad,eps);
  bad=b;bad.buffer[i].data=ptr(at(i)+1);reject(&bad,eps);
 }
 for(float bad:{0.f,-1.f,1e-5f,std::bit_cast<float>(uint32_t(0x7fc00000))})reject(&b,bad);
 auto alias=b;alias.buffer[LIE_QWEN_HMN_NEXT]=alias.buffer[LIE_QWEN_HMN_INJECT];
 assert(lie_hip_qwen_hc_moe_register_even(&alias,eps,stream));
 assert(launches.back().args[7]==launches.back().args[15]);
 const auto count=launches.size();assert(lie_hip_qwen_hc_moe_next_inject(&b,eps,stream));
 assert(launches.size()==count+1&&launches.back().symbol==17);
 std::printf("{\"GPU_used\":false,\"model_candidate\":%s,\"actual_16_argument_entry\":true,\"pre_enqueue_refusals\":%u,\"native_next_entry_preserved\":true,\"process_static_policy\":true}\n",expected_issue?"true":"false",refusals);
}
