// SPDX-License-Identifier: MIT
// Execute the actual shared SSM entry with CPU-only enqueue recording.
#include "lie/qwen_f16_projection.h"
#include "lie/qwen_ssm_q8_address.h"
#include "lie/qwen_ssm_component.h"
#include "lie/kernel_plan.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

static_assert(sizeof(lie_qwen_f16_projection_plan)==32);
static_assert(LIE_QWEN_F16_CONV_LDS_COLOUR==24);

struct __half {};
using hipStream_t=void *;
struct dim3 { unsigned x,y,z;explicit dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };
static unsigned native_calls,queries,failed_query,attention_frames;
static lie_qwen_f16_projection_plan observed_native{};
namespace lie::qwen_hip::f16_projection {
template<int Mode> inline constexpr int DenseF16SsmQ8AddressKernel=Mode+20;
template<int...> inline constexpr int DenseF16SsmLdsColourKernel=30;
template<int...> inline constexpr int DenseF16SsmGrid4FixedKernel=31;
inline constexpr int SsmConvBoundaryKernel=29;
struct AttentionProjectionOutput { std::array<uint64_t,9> words; };
static_assert(sizeof(AttentionProjectionOutput)==72);
static bool DenseF16SsmGemmOwned(const void *,const __half *,const float *,
    const float *,float *,float *,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,
    hipStream_t,const lie_qwen_f16_projection_plan &p) {
  ++native_calls;observed_native=p;return true;
}
}
struct Launch { int kernel;dim3 grid,block;void *stream;std::vector<uintptr_t> args; };
static std::vector<Launch> launches;
template<class T> static uintptr_t argument(T value) {
  if constexpr(std::is_pointer_v<T>)return reinterpret_cast<uintptr_t>(value);
  else if constexpr(std::is_integral_v<T>)return static_cast<uintptr_t>(value);
  else {
    static_assert(std::is_same_v<T,lie::qwen_hip::f16_projection::AttentionProjectionOutput>);
    for(auto word:value.words)assert(word==0);
    ++attention_frames;return 0;
  }
}
template<class... T>static void record(int kernel,dim3 grid,dim3 block,
    unsigned lds,void *stream,T... args) {
  assert(lds==0);launches.push_back({kernel,grid,block,stream,{argument(args)...}});
}
constexpr int hipSuccess=0;
[[maybe_unused]] static int error(){return ++queries==failed_query?1:0;}
#define hipGetLastError error
#define hipLaunchKernelGGL(kernel,grid,block,lds,stream,...) record(kernel,grid,block,lds,stream,__VA_ARGS__)
#include "../kernels/hip/qwen_flash/ssm_q8_model_entry.inc"
#undef hipGetLastError
#undef hipLaunchKernelGGL

int main() {
  const auto ptr=[](uintptr_t x){return reinterpret_cast<void *>(x);};
  const std::array<uintptr_t,6> base{0x10000000,0x20000000,0x21000000,0x22000000,0x30000000,0x60000000};
  void *stream=ptr(0x70000000);
#if defined(LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC) && LIE_QWEN_SSM_Q8_BUFFER_MODEL_DIAGNOSTIC
  const bool enabled=lie_kernel_variant_enabled(false,std::getenv("LIE_DIAG_SSM_Q8_BUFFER"));
#elif defined(LIE_QWEN_SSM_Q8_BUFFER_ENABLED) && LIE_QWEN_SSM_Q8_BUFFER_ENABLED
  const bool enabled=true;
#else
  const bool enabled=false;
#endif
#if defined(LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC) && LIE_QWEN_SSM_LDS_COLOUR_MODEL_DIAGNOSTIC
  const bool coloured=lie_kernel_variant_enabled(false,std::getenv("LIE_DIAG_SSM_LDS_COLOUR"));
#elif defined(LIE_QWEN_SSM_LDS_COLOUR_ENABLED) && LIE_QWEN_SSM_LDS_COLOUR_ENABLED
  const bool coloured=true;
#else
  const bool coloured=false;
#endif
#if defined(LIE_QWEN_SSM_GRID4_FIXED_ENABLED) && LIE_QWEN_SSM_GRID4_FIXED_ENABLED
  const bool fixed_grid=true;
#else
  const bool fixed_grid=false;
#endif
  unsigned valid=0,refused=0,fallbacks=0,selected=0,sticky=0,policy_checks=0;
  auto call=[&](const auto &b,bool tile,uint32_t n,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps){
    return lie_hip_qwen_f16_ssm_variant(tile,ptr(b[0]),ptr(b[1]),static_cast<const float *>(ptr(b[2])),
      static_cast<const float *>(ptr(b[3])),static_cast<float *>(ptr(b[4])),static_cast<float *>(ptr(b[5])),n,m,k,channels,taps,stream);
  };
  for(bool tile:{false,true})for(uint32_t n:{1024u,1025u,2047u,2048u,2049u,8192u})
    for(unsigned phase=0;phase<16;phase+=2) {
      auto b=base;b[0]+=phase;native_calls=queries=failed_query=attention_frames=0;launches.clear();
      assert(call(b,tile,n,16384,2560,10240,4));++valid;
      lie_qwen_f16_projection_plan expected{};assert(lie_qwen_f16_ssm_variant_plan_make(tile,n,16384,2560,&expected));
      if(enabled&&!tile&&n==2048) {
        assert(native_calls==0&&queries==2&&launches.size()==2&&attention_frames==1);++selected;
        const auto &a=launches[0];const auto &z=launches[1];
        assert(a.kernel==(fixed_grid?31:coloured?30:22)&&a.grid.x==16&&a.grid.y==64&&a.grid.z==1&&a.block.x==256&&a.stream==stream);
        assert((a.args==std::vector<uintptr_t>{b[0],b[1],b[4],n,16384,2560,0,0,0,b[2],b[5],0}));
        assert(z.kernel==29&&z.grid.x==40&&z.grid.y==64&&z.grid.z==3&&z.block.x==256&&z.stream==stream);
        assert((z.args==std::vector<uintptr_t>{b[4],b[2],b[3],b[5],n,10240,16384}));
      } else {assert(native_calls==1&&queries==0&&launches.empty());assert(observed_native.route==expected.route&&observed_native.grid_y==expected.grid_y);++fallbacks;}
    }
  for(unsigned i=0;i<6;++i) {
    auto b=base;b[i]=0;const auto before=launches.size();const auto native=native_calls;
    assert(!call(b,false,2048,16384,2560,10240,4)&&launches.size()==before&&native_calls==native);++refused;
    b=base;++b[i];launches.clear();native_calls=queries=0;
    assert(call(b,false,2048,16384,2560,10240,4)&&native_calls==1&&launches.empty());++fallbacks;
  }
  for(uint32_t n:{0u,1u,32u,1023u}){assert(!call(base,false,n,16384,2560,10240,4));++refused;}
  assert(!call(base,false,2048,16383,2560,10240,4));assert(!call(base,false,2048,16384,2559,10240,4));
  assert(!call(base,false,2048,16384,2560,10239,4));assert(!call(base,false,2048,16384,2560,10240,3));refused+=4;
  lie_qwen_f16_projection_plan p{};assert(lie_qwen_f16_ssm_variant_plan_make(false,2048,16384,2560,&p));
  assert(lie_qwen_f16_ssm_buffer_select(&p,2048,ptr(base[0]),true));
  assert(!lie_qwen_f16_ssm_buffer_select(&p,2048,ptr(base[0]),false));
  for(uint32_t n:{0u,1u,32u,1023u,1024u,2047u,2049u,8192u,UINT32_MAX}) {
    assert(!lie_qwen_f16_ssm_buffer_select(&p,n,ptr(base[0]),true));++policy_checks;
  }
  for(unsigned field=0;field<8;++field) {
    auto q=p;
    switch(field){case 0:q.route=LIE_QWEN_F16_CONV_TILE128;break;case 1:++q.grid_x;break;case 2:++q.grid_y;break;
      case 3:++q.threads;break;case 4:++q.inject_parts;break;case 5:++q.inject_threads;break;
      case 6:++q.boundary_grid_x;break;case 7:++q.boundary_grid_y;break;}
    assert(!lie_qwen_f16_ssm_buffer_select(&q,2048,ptr(base[0]),true));++policy_checks;
  }
  assert(!lie_qwen_f16_ssm_buffer_select(nullptr,2048,ptr(base[0]),true));
  for(uintptr_t w:{uintptr_t(0),base[0]+1,UINTPTR_MAX-1}) {
    assert(!lie_qwen_f16_ssm_buffer_select(&p,2048,ptr(w),true));++policy_checks;
  }
  if(enabled)for(unsigned failure:{1u,2u}) {
    launches.clear();native_calls=queries=0;failed_query=failure;
    assert(!call(base,false,2048,16384,2560,10240,4)&&native_calls==0&&queries==failure&&launches.size()==failure);++sticky;
  }
  unsigned layout_checks=0;
  auto layout=[&](const auto &b,bool qualified,bool tile,uint32_t n,lie_qwen_f16_projection_plan *out,bool fixed=false) {
    const auto make=fixed?lie_qwen_ssm_grid4_fixed_plan:lie_qwen_ssm_lds_layout_plan;
    return make(qualified,tile,ptr(b[0]),ptr(b[1]),
      static_cast<const float *>(ptr(b[2])),static_cast<const float *>(ptr(b[3])),
      static_cast<const float *>(ptr(b[4])),static_cast<const float *>(ptr(b[5])),
      n,16384,2560,10240,4,out);
  };
  lie_qwen_f16_projection_plan layout_plan{};
  assert(layout(base,true,false,2048,&layout_plan));
  assert(layout_plan.route==LIE_QWEN_F16_CONV_LDS_COLOUR);
  layout_plan.route=p.route;assert(!std::memcmp(&layout_plan,&p,sizeof p));++layout_checks;
  for(unsigned i=0;i<6;++i)for(unsigned j=0;j<6;++j)if(i!=j) {
    auto b=base;b[i]=b[j];layout_plan=p;
    assert(!layout(b,true,false,2048,&layout_plan));
    assert(!std::memcmp(&layout_plan,&p,sizeof p));++layout_checks;
  }
  for(unsigned i=0;i<6;++i) {
    auto b=base;b[i]=UINTPTR_MAX-15;layout_plan=p;
    assert(!layout(b,true,false,2048,&layout_plan));
    assert(!std::memcmp(&layout_plan,&p,sizeof p));++layout_checks;
  }
  assert(!layout(base,false,false,2048,&layout_plan));
  assert(!layout(base,true,true,2048,&layout_plan));
  assert(!layout(base,true,false,2047,&layout_plan));
  assert(!layout(base,true,false,2048,nullptr));layout_checks+=4;
  assert(layout(base,true,false,2048,&layout_plan,true));
  assert(layout_plan.route==LIE_QWEN_F16_CONV_GRID4_FIXED);
  layout_plan.route=p.route;assert(!std::memcmp(&layout_plan,&p,sizeof p));++layout_checks;
  for(unsigned i=0;i<6;++i)for(unsigned j=0;j<6;++j)if(i!=j) {
    auto b=base;b[i]=b[j];layout_plan=p;
    assert(!layout(b,true,false,2048,&layout_plan,true));
    assert(!std::memcmp(&layout_plan,&p,sizeof p));++layout_checks;
  }
  for(unsigned i=0;i<6;++i) {
    auto b=base;b[i]=UINTPTR_MAX-15;layout_plan=p;
    assert(!layout(b,true,false,2048,&layout_plan,true));
    assert(!std::memcmp(&layout_plan,&p,sizeof p));++layout_checks;
  }
  for(uint32_t rows:{0u,1u,32u,1023u,1024u,2047u,2049u,8192u,UINT32_MAX}) {
    layout_plan=p;
    assert(!layout(base,true,false,rows,&layout_plan,true));
    assert(!std::memcmp(&layout_plan,&p,sizeof p));++layout_checks;
  }
  assert(!layout(base,false,false,2048,&layout_plan,true));
  assert(!layout(base,true,true,2048,&layout_plan,true));
  assert(!layout(base,true,false,2048,nullptr,true));layout_checks+=3;
  std::printf("{\"GPU_used\":false,\"enabled\":%s,\"layout_enabled\":%s,\"fixed_grid_enabled\":%s,\"valid_calls\":%u,\"native_fallbacks\":%u,\"buffer_calls\":%u,\"refusals\":%u,\"policy_checks\":%u,\"layout_checks\":%u,\"sticky_failure_checks\":%u}\n",enabled?"true":"false",coloured?"true":"false",fixed_grid?"true":"false",valid,fallbacks,selected,refused,policy_checks,layout_checks,sticky);
}
