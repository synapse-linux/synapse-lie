// SPDX-License-Identifier: MIT
// CPU enqueue recorder for the actual shared entry. No numerical GPU execution.
#include "lie/qwen_iq2_commit.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include <vector>

struct __half {};
using hipStream_t=void *;
struct dim3 { unsigned x,y,z; explicit dim3(unsigned a=1,unsigned b=1,unsigned c=1):x(a),y(b),z(c){} };
namespace lie::qwen_hip::routed {
template<int BN> inline constexpr int RoutedIq2FeatureWideKernel=BN;
template<int BN> inline constexpr int RoutedIq2WeightGlobal32Kernel=BN+1000;
}
struct Launch { int kernel;dim3 grid,block;void *stream;std::vector<uintptr_t> args; };
static std::vector<Launch> launches;
static unsigned queries,candidate_calls;
static bool fail_candidate;
template<class T> static uintptr_t argument(T p) {
  if constexpr(std::is_pointer_v<T>)return reinterpret_cast<uintptr_t>(p);
  else if constexpr(std::is_null_pointer_v<T>)return 0;
  else return static_cast<uintptr_t>(p);
}
template<class... T> static void record(int kernel,dim3 grid,dim3 block,
    unsigned lds,void *stream,T... args) {
  assert(lds==0);launches.push_back({kernel,grid,block,stream,{argument(args)...}});
}
static int error(){++queries;return 0;}
constexpr int hipSuccess=0;
#define hipGetLastError error
#define hipLaunchKernelGGL(kernel,grid,block,lds,stream,...) record(kernel,grid,block,lds,stream,__VA_ARGS__)
#define LIE_IQ2_FEATURE_WIDE_TILE_ROWS 128
#define LIE_IQ2_FEATURE_ADDRESS_QUALIFICATION 1
#define LIE_FEATURE_ENTRY recorded_global32
#define RoutedIq2FeatureWideKernel RoutedIq2WeightGlobal32Kernel
#include "../kernels/hip/qwen_flash/iq2_feature_wide_entry.inc"
#undef RoutedIq2FeatureWideKernel
#undef LIE_FEATURE_ENTRY
#undef LIE_IQ2_FEATURE_ADDRESS_QUALIFICATION
extern "C" bool lie_hip_qwen_iq2_weight_global32(const lie_qwen_routed_request *r,
    const lie_qwen_routed_bindings *b,void *stream) {
  ++candidate_calls;
  if(fail_candidate)return false;
  return recorded_global32(r,b,stream);
}
#define LIE_FEATURE_ENTRY lie_hip_qwen_iq2_feature_wide128
#include "../kernels/hip/qwen_flash/iq2_feature_wide_entry.inc"
#undef LIE_FEATURE_ENTRY
#undef hipLaunchKernelGGL
#undef hipGetLastError

int main() {
#if defined(LIE_TEST_EXPECT_GLOBAL32)
  const bool enabled=LIE_TEST_EXPECT_GLOBAL32 != 0;
#elif defined(LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC) && LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC
  const bool enabled=lie_qwen_iq2_commit_enabled(false,std::getenv("LIE_DIAG_IQ2_WEIGHT_GLOBAL32"));
#elif defined(LIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED) && LIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED
  const bool enabled=true;
#else
  const bool enabled=false;
#endif
  const auto ptr=[](uintptr_t p){return reinterpret_cast<void *>(p);};
  const auto ints=[&](uintptr_t p){return static_cast<const int32_t *>(ptr(p));};
  const lie_qwen_routed_bindings b={ptr(0x100000),ptr(0x200000),ptr(0x300000),nullptr,nullptr,
      ints(0x400000),ints(0x500000),ints(0x600000),ints(0x700000),ptr(0x800000),nullptr};
  const lie_qwen_routed_request base={LIE_QWEN_ROUTED_IQ2_PAIR,16,128,512,640,2560,false};
  void *stream=ptr(0x900000);
  unsigned valid=0,refused=0,scope_cases=0;
  const std::vector<uintptr_t> expected={0x100000,0x300000,0x400000,0x500000,
      0x600000,0x700000,0,0x800000,0,640,2560,0x200000};
  for(uint32_t count:{1u,2u,31u,127u,128u,256u,512u,1024u,UINT32_MAX}) {
    auto r=base;r.tiles=count;launches.clear();candidate_calls=queries=0;
    assert(lie_hip_qwen_iq2_feature_wide128(&r,&b,stream));
    assert(launches.size()==1&&candidate_calls==unsigned(enabled)&&queries==0);
    const auto &l=launches.front();
    assert(l.kernel==(enabled?1128:128)&&l.grid.x==5&&l.grid.y==count&&l.grid.z==1);
    assert(l.block.x==256&&l.block.y==1&&l.block.z==1&&l.stream==stream&&l.args==expected);
    ++valid;
  }
  for(unsigned fault=0;fault<20;++fault) {
    auto r=base;auto bad=b;launches.clear();candidate_calls=queries=0;
    switch(fault) {
      case 0:r.tile_rows=64;break;case 1:r.tile_rows=16;break;
      case 2:r.storage_type=10;break;case 3:r.storage_type=12;break;
      case 4:r.m=639;break;case 5:r.k=2304;break;case 6:r.tiles=0;break;
      case 7:r.packed=true;break;case 8:r.operation=LIE_QWEN_ROUTED_Q2;break;
      case 9:r.m=SIZE_MAX;break;case 10:r.k=SIZE_MAX;break;
      case 11:bad.weights=nullptr;break;case 12:bad.up=nullptr;break;
      case 13:bad.input=nullptr;break;case 14:bad.tiles=nullptr;break;
      case 15:bad.bounds=nullptr;break;case 16:bad.rows_in=nullptr;break;
      case 17:bad.rows_out=nullptr;break;case 18:bad.output=nullptr;break;
      case 19:r.operation=LIE_QWEN_ROUTED_F16_PAIR;break;
    }
    assert(!lie_hip_qwen_iq2_feature_wide128(&r,&bad,stream));
    assert(launches.empty()&&candidate_calls==0&&queries==0);++refused;
  }
  launches.clear();candidate_calls=queries=0;
  assert(!lie_hip_qwen_iq2_feature_wide128(nullptr,&b,stream));
  assert(!lie_hip_qwen_iq2_feature_wide128(&base,nullptr,stream));
  assert(launches.empty()&&candidate_calls==0&&queries==0);
  if(enabled) {
    fail_candidate=true;
    assert(!lie_hip_qwen_iq2_feature_wide128(&base,&b,stream));
    assert(candidate_calls==1&&launches.empty()&&queries==0);
    fail_candidate=false;
  }
  // Existing C17 caller gates, including restored-prefix/context capacity.
  // This is host admission evidence; the model launch still needs a GPU trace.
  for(uint32_t frontier=2048;frontier<=264192;frontier+=2048) {
    for(bool ordinary:{false,true})for(uint32_t capacity:{8192u,262144u}) {
      lie_qwen_iq2_prefill_scope s={frontier-2048,2048,capacity,ordinary,false};
      lie_qwen_iq2_commit_request c={base,2048,512,10,true,true,
          ordinary&&lie_qwen_iq2_feature_wide_normal_scope_allowed(&s)};
      assert(lie_qwen_iq2_feature_wide_select(&c,128)==(ordinary&&frontier<=8192));
      ++scope_cases;
    }
  }
  std::printf("{\"GPU_used\":false,\"global32_enabled\":%s,\"actual_entry_calls\":%u,\"invalid_no_enqueue\":%u,\"scope_cases\":%u,\"argument_count\":12,\"native_retry_after_candidate_failure\":false}\n",
      enabled?"true":"false",valid,refused,scope_cases);
}
