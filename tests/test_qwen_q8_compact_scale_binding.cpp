// SPDX-License-Identifier: MIT
// Actual private entry with host-only launch/error recording; no HIP runtime.
#include "../tools/qualification/q8-compact-scales-binding.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>

#ifndef LIE_Q8_SCALE_ENTRY
#define LIE_Q8_SCALE_ENTRY lie_qualify_q8_compact_scales
#endif
#ifndef LIE_Q8_SCALE_KERNEL
#define LIE_Q8_SCALE_KERNEL mul_mat_vec_q8_k_compact_scales
#endif
namespace lie::qwen_hip::vector {
struct block_q8_0{};struct block_q8_1{};
inline constexpr int LIE_Q8_SCALE_KERNEL=13;
}
using hipStream_t=void*;
struct dim3 {unsigned x,y,z;explicit dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}};
static unsigned calls,queries;static int launch_error;
static dim3 grid_seen,block_seen;static void* stream_seen;
static std::array<std::uintptr_t,3> args_seen;
static void record(int symbol,dim3 grid,dim3 block,unsigned shared,void* stream,
    const void* weights,const void* input,void* output) {
  assert(symbol==13&&shared==0);++calls;grid_seen=grid;block_seen=block;stream_seen=stream;
  args_seen={reinterpret_cast<std::uintptr_t>(weights),reinterpret_cast<std::uintptr_t>(input),reinterpret_cast<std::uintptr_t>(output)};
}
static int error(){++queries;return launch_error;}
constexpr int hipSuccess=0;
#define hipGetLastError error
#define hipLaunchKernelGGL(kernel,grid,block,shared,stream,...) record(kernel,grid,block,shared,stream,__VA_ARGS__)
#include "../kernels/hip/qwen_flash/q8_compact_scales_entry.inc"
#undef hipGetLastError
#undef hipLaunchKernelGGL

int main() {
  auto ptr=[](std::uintptr_t n){return reinterpret_cast<void*>(n);};
  void* stream=ptr(0x30000000);
  unsigned valid=0,refused=0;
  for(unsigned m:{16384u,13312u}) {
    lie_qwen_dense_request r{8,2560,m,1,false,2560};
    lie_q8_compact_scales_binding b{ptr(0x10000000),ptr(0x20000000),
      static_cast<float*>(ptr(0x21000000)),std::size_t(m)*80*34,80*36,std::size_t(m)*4};
    const auto c=calls,q=queries;
    assert(LIE_Q8_SCALE_ENTRY(&b,&r,stream)==0);
    assert(calls==c+1&&queries==q+1&&stream_seen==stream);
    const std::array<std::uintptr_t,3> expected{0x10000000,0x20000000,0x21000000};
    assert(args_seen==expected&&grid_seen.x==m&&grid_seen.y==1&&grid_seen.z==1);
    assert(block_seen.x==64&&block_seen.y==1&&block_seen.z==1);++valid;
    auto refuse=[&](const lie_q8_compact_scales_binding* binding,const lie_qwen_dense_request* request){
      const auto n=calls,q0=queries;
      assert(LIE_Q8_SCALE_ENTRY(binding,request,stream)==-1);
      assert(calls==n&&queries==q0);++refused;
    };
    refuse(nullptr,&r);refuse(&b,nullptr);
    for(unsigned field=0;field<6;++field) {
      auto wrong=r;
      switch(field){case 0:wrong.storage_type=1;break;case 1:wrong.k=2048;break;
        case 2:wrong.m=640;break;case 3:wrong.rows=2;break;case 4:wrong.prefill=true;break;
        default:wrong.rows=0;break;}
      refuse(&b,&wrong);
    }
    for(unsigned field=0;field<12;++field) {
      auto wrong=b;
      switch(field){case 0:wrong.weights=nullptr;break;case 1:wrong.input=nullptr;break;
        case 2:wrong.output=nullptr;break;case 3:wrong.weight_bytes--;break;
        case 4:wrong.input_bytes--;break;case 5:wrong.output_bytes--;break;
        case 6:wrong.weights=ptr(0x10000001);break;case 7:wrong.input=ptr(0x20000002);break;
        case 8:wrong.output=static_cast<float*>(ptr(0x21000002));break;
        case 9:wrong.input=wrong.weights;break;case 10:wrong.output=static_cast<float*>(const_cast<void*>(wrong.input));break;
        default:wrong.weights=ptr(UINTPTR_MAX-1);break;}
      refuse(&wrong,&r);
    }
    launch_error=1;const auto n=calls,q0=queries;
    assert(LIE_Q8_SCALE_ENTRY(&b,&r,stream)==-3);
    assert(calls==n+1&&queries==q0+1);launch_error=0;
  }
  std::printf("{\"GPU_used\":false,\"actual_3arg_launches\":%u,\"pre_enqueue_refusals\":%u,\"sticky_error\":true}\n",valid,refused);
}
