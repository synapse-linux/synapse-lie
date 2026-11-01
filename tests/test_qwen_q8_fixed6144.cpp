// SPDX-License-Identifier: MIT
// Real C17 eligibility and HIP-entry source; CPU recorder, never GPU evidence.
#include "lie/qwen_q8_fixed6144.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace lie::qwen_hip::vector {
struct block_q8_1 {};
template<int row_waves> constexpr int mul_mat_vec_q8_fixed6144=37;
}
using hipStream_t=void*;
struct dim3 {
  unsigned x,y,z;
  explicit dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}
};
static unsigned launches,queries;
static int next_error;
static void* seen_stream;
static std::array<std::uintptr_t,3> seen_arguments;
static void record(int symbol,dim3 grid,dim3 block,unsigned shared,void* stream,
    const void* weights,const void* input,float* output) {
  assert(symbol==37&&grid.x==2560&&grid.y==1&&grid.z==1);
  assert(block.x==32&&block.y==1&&block.z==1&&shared==0);
  ++launches;seen_stream=stream;
  seen_arguments={reinterpret_cast<std::uintptr_t>(weights),
      reinterpret_cast<std::uintptr_t>(input),reinterpret_cast<std::uintptr_t>(output)};
}
static int error(){++queries;return next_error;}
constexpr int hipSuccess=0;
#define hipGetLastError error
#define hipLaunchKernelGGL(kernel,grid,block,shared,stream,...) record(kernel,grid,block,shared,stream,__VA_ARGS__)
#include "../kernels/hip/qwen_flash/q8_fixed6144_entry.inc"
#undef hipLaunchKernelGGL
#undef hipGetLastError

int main() {
  auto ptr=[](std::uintptr_t n){return reinterpret_cast<void*>(n);};
  lie_qwen_dense_request r{LIE_GGUF_Q8_0,6144,2560,1,false,0};
  lie_qwen_q8_fixed6144_binding b{ptr(0x10000000),ptr(0x20000000),
    static_cast<float*>(ptr(0x30000000)),std::size_t(2560)*192*34,192*36,2560*4};
  lie_qwen_vector_plan p{};
  assert(lie_qwen_q8_fixed6144_bind(&b,&r,true,&p));
  assert(p.route==LIE_QWEN_VECTOR_SINGLE&&p.specialization==1&&p.grid_x==2560&&
         p.grid_y==1&&p.threads==32&&p.input_stride==192&&!p.gated&&!p.ragged);
  unsigned refusals=0;
  auto refuse=[&](const lie_qwen_q8_fixed6144_binding* binding,
      const lie_qwen_dense_request* request,bool ordinary=true) {
    lie_qwen_vector_plan before;
    std::memset(&before,0x6b,sizeof before);auto after=before;
    const auto calls=launches,q=queries;
    assert(!lie_qwen_q8_fixed6144_bind(binding,request,ordinary,&after));
    assert(std::memcmp(&before,&after,sizeof before)==0);
    assert(lie_hip_qwen_q8_fixed6144(binding,request,ordinary,nullptr)==-1);
    assert(launches==calls&&queries==q);++refusals;
  };
  refuse(nullptr,&r);refuse(&b,nullptr);refuse(&b,&r,false);
  for(unsigned field=0;field<5;++field) {
    auto wrong=r;
    switch(field){case 0:wrong.storage_type=LIE_GGUF_F16;break;
      case 1:wrong.rows=2;break;case 2:wrong.prefill=true;break;
      case 3:wrong.k=2560;break;default:wrong.m=16384;break;}
    refuse(&b,&wrong);
  }
  for(unsigned rows:{0u,8u,32u,2048u,UINT32_MAX}){auto wrong=r;wrong.rows=rows;refuse(&b,&wrong);}
  for(unsigned k:{0u,640u,6112u,6176u,UINT32_MAX}){auto wrong=r;wrong.k=k;refuse(&b,&wrong);}
  for(unsigned m:{0u,2559u,2561u,13312u,UINT32_MAX}){auto wrong=r;wrong.m=m;refuse(&b,&wrong);}
  for(unsigned field=0;field<18;++field) {
    auto wrong=b;
    switch(field){case 0:wrong.weights=nullptr;break;case 1:wrong.input=nullptr;break;
      case 2:wrong.output=nullptr;break;case 3:--wrong.weight_bytes;break;
      case 4:--wrong.input_bytes;break;case 5:--wrong.output_bytes;break;
      case 6:wrong.weights=ptr(0x10000001);break;case 7:wrong.input=ptr(0x20000002);break;
      case 8:wrong.output=static_cast<float*>(ptr(0x30000002));break;
      case 9:wrong.input=wrong.weights;break;
      case 10:wrong.output=static_cast<float*>(const_cast<void*>(wrong.weights));break;
      case 11:wrong.output=static_cast<float*>(const_cast<void*>(wrong.input));break;
      case 12:wrong.weights=ptr(UINTPTR_MAX-1);break;
      case 13:wrong.input=ptr(UINTPTR_MAX-3);break;
      case 14:wrong.output=static_cast<float*>(ptr(UINTPTR_MAX-3));break;
      case 15:wrong.weight_bytes=SIZE_MAX;break;case 16:wrong.input_bytes=SIZE_MAX;break;
      default:wrong.output_bytes=SIZE_MAX;break;}
    refuse(&wrong,&r);
  }
  assert(!lie_qwen_q8_fixed6144_plan_make(&r,true,nullptr));
  assert(!lie_qwen_q8_fixed6144_bind(&b,&r,true,nullptr));
  auto stream=ptr(0x40000000);
  assert(lie_hip_qwen_q8_fixed6144(&b,&r,true,stream)==0);
  const std::array<std::uintptr_t,3> expected{0x10000000,0x20000000,0x30000000};
  assert(seen_arguments==expected&&seen_stream==stream&&launches==1&&queries==1);
  next_error=1;
  assert(lie_hip_qwen_q8_fixed6144(&b,&r,true,stream)==-3);
  assert(launches==2&&queries==2);
  std::printf("{\"GPU_used\":false,\"pre_enqueue_refusals\":%u,\"actual_entry_launches\":%u,\"enqueue_error_preserved\":true,\"non_MTP_gate_checked\":true}\n",refusals,launches);
}
