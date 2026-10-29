// SPDX-License-Identifier: MIT
// Compile the actual private entry with host-only launch tags; no HIP runtime.
#include "lie/qwen_routed.h"
#include "q2-weight-panel-probe.h"
#include "reference/qwen_routed_recorder.hpp"
#include <array>
#include <cassert>
#include <iostream>

namespace ref = lie::routed_reference;
using ref::dim3;
using ref::hipStream_t;
using ref::hipSuccess;
namespace lie::qwen_hip::routed {
using namespace lie::routed_reference;
template<WeightType T,int BM,int BN,int BK,bool Pair,bool Packed,bool Scaled,
         bool Banks>
inline constexpr KernelTag RoutedQ2WeightPanelKernel = [] {
  static_assert(T==WeightType::kQ2_K && BM==128 && BN==48 && BK==2);
  static_assert(!Pair && !Packed && Scaled && !Banks);
  return KernelTag{"RoutedQ2WeightPanelKernel",10,128,48,2,false,false,true};
}();
}
static constexpr ref::KernelTag Q2WeightPanelPackKernel{"Q2WeightPanelPackKernel",10,128,48,2,false,false,true};
static unsigned queries;
static int last_error;
static void* seen_stream;
static int simulatedLastError() { ++queries; return last_error; }
#define hipGetLastError simulatedLastError
#define hipLaunchKernelGGL(kernel,grid,block,shared,stream,...) \
  (seen_stream=(stream), ref::record(kernel,grid,block,__VA_ARGS__))
#include "actual-q2-weight-panel-entry.inc"
#undef hipLaunchKernelGGL
#undef hipGetLastError

int main() {
  auto pointer=[](uintptr_t n){return reinterpret_cast<void*>(n);};
  lie_qwen_routed_request r{LIE_QWEN_ROUTED_Q2_SCALED_HALF,10,48,513,2560,640,false};
  lie_qwen_routed_bindings b{pointer(0x1000),pointer(0x1100),pointer(0x2000),
    static_cast<float*>(pointer(0x2100)),static_cast<float*>(pointer(0x2200)),
    static_cast<int32_t*>(pointer(0x3000)),static_cast<int32_t*>(pointer(0x3100)),
    static_cast<int32_t*>(pointer(0x3200)),static_cast<int32_t*>(pointer(0x3300)),
    pointer(0x4000),pointer(0x4100)};
  auto* stream=pointer(0x5500);
  const void* panel=pointer(0x40000000);
  const std::vector<uintptr_t> expected{0x40000000,0x2000,0x3000,0x3100,
    0x3300,0x3300,0,0x4100,0,2560,640,0x2100};
  for (uint32_t tiles: {1u,2u,513u,65535u}) {
    r.tiles=tiles;
    const auto before=queries;
    assert(lie_qualify_q2_weight_panel(&r,&b,panel,330301440,stream));
    assert(queries==before+1 && seen_stream==stream);
    const auto& l=ref::launches.back();
    assert(l.kernel=="RoutedQ2WeightPanelKernel" && l.grid.x==20 && l.grid.y==tiles && l.grid.z==1);
    assert(l.block.x==256 && l.block.y==1 && l.block.z==1 && l.args==expected);
  }
  auto refuse=[&](const lie_qwen_routed_request* request,const lie_qwen_routed_bindings* bindings){
    const auto n=ref::launches.size();const auto q=queries;
    assert(!lie_qualify_q2_weight_panel(request,bindings,panel,330301440,stream));
    assert(ref::launches.size()==n && queries==q);
  };
  refuse(nullptr,&b);refuse(&r,nullptr);
  for(unsigned field=0;field<7;++field){
    auto q=r;
    switch(field){case 0:q.m--;break;case 1:q.k=768;break;case 2:q.tile_rows=16;break;
      case 3:q.packed=true;break;case 4:q.storage_type=8;break;case 5:q.tiles=0;break;
      default:q.operation=LIE_QWEN_ROUTED_Q2_SCALED;}
    refuse(&q,&b);
  }
  for(unsigned field=0;field<9;++field){
    auto v=b;
    switch(field){case 0:v.weights=nullptr;break;case 1:v.input=nullptr;break;
      case 2:v.tiles=nullptr;break;case 3:v.bounds=nullptr;break;case 4:v.rows_in=nullptr;break;
      case 5:v.rows_out=nullptr;break;case 6:v.inverse=nullptr;break;
      case 7:v.output_half=nullptr;break;default:v.weights=nullptr;v.input=nullptr;}
    refuse(&r,&v);
  }
  for(const void* bad_panel: {static_cast<const void*>(nullptr),static_cast<const void*>(pointer(0x1000)),static_cast<const void*>(pointer(0x1001)),static_cast<const void*>(pointer(UINTPTR_MAX-3))}) {
    const auto n=ref::launches.size();
    assert(!lie_qualify_q2_weight_panel(&r,&b,bad_panel,330301440,stream));
    assert(ref::launches.size()==n);
  }
  { const auto n=ref::launches.size();
    assert(!lie_qualify_q2_weight_panel(&r,&b,panel,330301439,stream));
    assert(ref::launches.size()==n); }
  for(unsigned experts: {1u,2u,512u}) {
    assert(lie_qualify_q2_weight_panel_pack(b.weights,330301440,const_cast<void*>(panel),330301440,experts,stream));
    const auto& l=ref::launches.back();
    assert(l.kernel=="Q2WeightPanelPackKernel" && l.grid.x==experts*20 && l.grid.y==1 && l.grid.z==1);
    assert(l.block.x==256 && l.args==std::vector<uintptr_t>({0x1000,0x40000000}));
  }
  { const auto n=ref::launches.size();
    assert(!lie_qualify_q2_weight_panel_pack(b.weights,330301439,const_cast<void*>(panel),330301440,512,stream));
    assert(!lie_qualify_q2_weight_panel_pack(b.weights,330301440,const_cast<void*>(panel),330301440,0,stream));
    assert(!lie_qualify_q2_weight_panel_pack(b.weights,330301440,const_cast<void*>(panel),330301440,513,stream));
    assert(!lie_qualify_q2_weight_panel_pack(b.weights,330301440,const_cast<void*>(b.weights),330301440,512,stream));
    assert(ref::launches.size()==n); }
  last_error=1;const auto n=ref::launches.size();const auto q=queries;
  assert(!lie_qualify_q2_weight_panel(&r,&b,panel,330301440,stream));
  assert(ref::launches.size()==n+1 && queries==q+1);
  assert(!lie_qualify_q2_weight_panel_pack(b.weights,330301440,const_cast<void*>(panel),330301440,512,stream));
  std::cout << "Private weight-panel Q2 entries: exact12consumer/2pack arguments,borrowed stream,27refusals and both launch errors;CPU only\n";
}
