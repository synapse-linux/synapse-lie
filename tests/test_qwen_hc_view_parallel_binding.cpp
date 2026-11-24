// SPDX-License-Identifier: MIT
// Compile the actual private entry with a CPU recorder, without HIP/GPU use.
#define LIE_QWEN_HC_VIEW_PARALLEL_DIAGNOSTIC 1
#include "lie/hip_qwen_f16_projection.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <type_traits>

using __half=std::uint16_t;
using hipStream_t=void*;
struct dim3 {
  unsigned x,y,z;
  explicit dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){}
};
namespace lie::qwen_hip::f16_projection {
template<class=void> inline constexpr int HcQ8NormViewParallelKernel=17;
}
static unsigned launches,queries;
static int last_error;
static void* stream_seen;
static dim3 grid_seen,block_seen;
static std::array<std::uint64_t,9> arguments;
template<class T> static std::uint64_t bits(T value) {
  if constexpr(std::is_pointer_v<T>)return reinterpret_cast<std::uintptr_t>(value);
  else return value;
}
template<class... Args> static void record(int kernel,dim3 grid,dim3 block,
    unsigned shared,void* stream,Args... args) {
  static_assert(sizeof...(args)==9);
  assert(kernel==17&&shared==0);
  ++launches;grid_seen=grid;block_seen=block;stream_seen=stream;
  arguments={bits(args)...};
}
static int error() {++queries;return last_error;}
constexpr int hipSuccess=0;
#define hipGetLastError error
#define hipLaunchKernelGGL(kernel,grid,block,shared,stream,...) \
  record(kernel,grid,block,shared,stream,__VA_ARGS__)
#include "../kernels/hip/qwen_flash/hc_q8_view_parallel_entry.inc"
#undef hipLaunchKernelGGL
#undef hipGetLastError

static lie_qwen_hqv_binding binding(unsigned n) {
  lie_qwen_hqv_binding b{};b.rows=n;
  for(unsigned i=0;i<LIE_QWEN_HQV_COUNT;++i)
    b.span[i]={reinterpret_cast<void*>(std::uintptr_t(0x100000000ull)+
        std::uintptr_t(i)*0x10000000ull),0x10000000};
  b.span[LIE_QWEN_HQV_NEXT]=b.span[LIE_QWEN_HQV_INJECT];
  b.span[LIE_QWEN_HQV_MIX_HALF]=b.span[LIE_QWEN_HQV_NORM_HALF];
  assert(lie_qwen_hqv_valid(&b));return b;
}

int main() {
  void* stream=reinterpret_cast<void*>(std::uintptr_t(0x12345000));
  unsigned checks=0,refusals=0;
  for(unsigned n=96;n<=2049;++n) {
    const auto b=binding(n);const auto before=launches,q=queries;
    assert(lie_hip_qwen_hc_q8_norm_view_mix_parallel(&b,stream));
    assert(launches==before+1&&queries==q+1&&stream_seen==stream);
    assert(grid_seen.x==(n+127)/128&&grid_seen.y==40&&grid_seen.z==1);
    assert(block_seen.x==512&&block_seen.y==1&&block_seen.z==1);
    const std::array<std::uint64_t,9> expected={bits(b.span[LIE_QWEN_HQV_UP_W].data),
      bits(b.span[LIE_QWEN_HQV_LOW_HALF].data),bits(b.span[LIE_QWEN_HQV_MIX].data),n,
      bits(b.span[LIE_QWEN_HQV_RES].data),bits(b.span[LIE_QWEN_HQV_MIX_HALF].data),
      bits(b.span[LIE_QWEN_HQV_Q8].data),bits(b.span[LIE_QWEN_HQV_GAMMA].data),
      bits(b.span[LIE_QWEN_HQV_SCALES].data)};
    assert(arguments==expected);++checks;
  }
  auto b=binding(2048);
  const auto refuse=[&](const lie_qwen_hqv_binding* bad) {
    const auto l=launches,q=queries;
    assert(!lie_hip_qwen_hc_q8_norm_view_mix_parallel(bad,stream));
    assert(launches==l&&queries==q);++refusals;
  };
  refuse(nullptr);
  for(unsigned n:{0u,1u,8u,95u,2050u,UINT32_MAX}) {
    auto x=b;x.rows=n;refuse(&x);
  }
  for(unsigned s=0;s<LIE_QWEN_HQV_COUNT;++s) {
    auto x=b;x.span[s].data=nullptr;refuse(&x);
    x=b;x.span[s].bytes=1;refuse(&x);
    x=b;x.span[s].data=reinterpret_cast<void*>(bits(x.span[s].data)+1);refuse(&x);
    x=b;x.span[s].data=reinterpret_cast<void*>(UINTPTR_MAX-15);refuse(&x);
    for(unsigned j=0;j<s;++j) {
      x=b;x.span[s].data=x.span[j].data;
      const bool allowed=(s==LIE_QWEN_HQV_NEXT&&j==LIE_QWEN_HQV_INJECT)||
        (s==LIE_QWEN_HQV_MIX_HALF&&j==LIE_QWEN_HQV_NORM_HALF);
      if(allowed)assert(lie_hip_qwen_hc_q8_norm_view_mix_parallel(&x,stream));
      else refuse(&x);
      x.span[s].data=reinterpret_cast<void*>(bits(x.span[j].data)+16);refuse(&x);
    }
  }
  last_error=1;const auto l=launches,q=queries;
  assert(!lie_hip_qwen_hc_q8_norm_view_mix_parallel(&b,stream));
  assert(launches==l+1&&queries==q+1); // One failed enqueue, no native retry.
  std::printf("{\"GPU_used\":false,\"valid_9arg_launches\":%u,\"pre_enqueue_refusals\":%u,\"sticky_error\":true}\n",checks,refusals);
}
