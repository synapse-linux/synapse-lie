// SPDX-License-Identifier: MIT
// Same ggml/GSQHalo algorithm and provenance/license as hc_down_f16.hip.
// Qualified ordinary2048-row caller specialization; no representation change.
#if !((defined(LIE_QWEN_HC_DOWN_FIXED_SURFACE_ENABLED) && LIE_QWEN_HC_DOWN_FIXED_SURFACE_ENABLED) || \
      (defined(LIE_QWEN_HC_DOWN_FIXED_SURFACE_DIAGNOSTIC) && LIE_QWEN_HC_DOWN_FIXED_SURFACE_DIAGNOSTIC))
#error "Enable the qualified fixed HC surface or its isolated comparison"
#endif
#if (defined(LIE_HC_DOWN_HALF_ONLY) && LIE_HC_DOWN_HALF_ONLY) || \
    (defined(LIE_HC_DOWN_RETIRE_FINAL) && LIE_HC_DOWN_RETIRE_FINAL)
#error "HC fixed surface is one axis; retain both outputs and all native barriers"
#endif
#define LIE_QWEN_HC_DOWN_TEMPLATE_ONLY 1
#include "hc_down_f16.hip"
#undef LIE_QWEN_HC_DOWN_TEMPLATE_ONLY

#if LIE_QWEN_HC_Q4_RESIDUAL_ENABLED && LIE_QWEN_HC_DOWN_FIXED_SURFACE_ENABLED
#include "lie/qwen_hc_q4_residual.h"
#include "hc_down_input_panel.hpp"
#endif

namespace lie::qwen_hip::hc_down {
namespace {
__global__ void __launch_bounds__(256,1) HcDownFixedSurfaceKernel(
    const std::uint16_t* __restrict__ W,const std::uint16_t* __restrict__ X,
    float* __restrict__ D,__half* __restrict__ H) {
  constexpr int BM=64,BN=32,WTM=16,WTN=16,BK=256,NBUF=1;
  constexpr int M=320,K=10240,T=2048,ldw=10240,ldx=10240;
  constexpr float scale=0.25f;
#define LIE_HC_DOWN_SILU_HALF 1
#include "hc_down_f16_body.inc"
#undef LIE_HC_DOWN_SILU_HALF
}
}

#if LIE_QWEN_HC_Q4_RESIDUAL_ENABLED && LIE_QWEN_HC_DOWN_FIXED_SURFACE_ENABLED
template<unsigned Panel>
__global__ void __launch_bounds__(256,1) HcDownPackedPanel(
    const std::uint16_t* __restrict__ W,const std::uint16_t* __restrict__ X,
    float* __restrict__ D,__half* __restrict__ H) {
  constexpr int BM=64,BN=32,BK=256,WTM=16,WTN=16,NBUF=1;
  constexpr int M=320,K=10240,T=2048,ldw=10240,ldx=10240;
  constexpr float scale=0.25f;
#define LIE_HC_DOWN_SILU_HALF 1
#define LIE_HC_DOWN_INPUT_PANEL 1
#include "hc_down_f16_body.inc"
#undef LIE_HC_DOWN_INPUT_PANEL
#undef LIE_HC_DOWN_SILU_HALF
}
#endif
}

extern "C" bool lie_hip_qwen_hc_down_fixed_surface(
    const lie_qwen_hc_down_chain_bindings* b,void* stream) {
  lie_qwen_hc_down_chain_plan p{};
  if(!lie_qwen_hc_down_fixed_surface_plan_make(b,&p))return false;
  hipLaunchKernelGGL((lie::qwen_hip::hc_down::HcDownFixedSurfaceKernel),
      dim3(p.grid_x,p.grid_y),dim3(p.threads),0,static_cast<hipStream_t>(stream),
      static_cast<const std::uint16_t*>(b->weights),
      static_cast<const std::uint16_t*>(b->input),b->activated,
      static_cast<__half*>(b->half));
  return hipGetLastError()==hipSuccess;
}

#if LIE_QWEN_HC_Q4_RESIDUAL_ENABLED && LIE_QWEN_HC_DOWN_FIXED_SURFACE_ENABLED
static bool LaunchHcDownPanel32(const lie_qwen_hc_down_chain_bindings* b,
    const lie_qwen_hc_down_chain_plan& p, void* stream) {
  hipLaunchKernelGGL((lie::qwen_hip::hc_down::HcDownPackedPanel<32>),
      dim3(p.grid_x,p.grid_y),dim3(p.threads),0,static_cast<hipStream_t>(stream),
      static_cast<const std::uint16_t*>(b->weights),
      static_cast<const std::uint16_t*>(b->input),b->activated,
      static_cast<__half*>(b->half));
  return hipGetLastError()==hipSuccess;
}

extern "C" bool lie_hip_qwen_hc_down_panel32(
    const lie_qwen_hc_down_chain_bindings* b,void* stream) {
  lie_qwen_hc_down_chain_plan p{};
  return lie_qwen_hc_down_fixed_surface_plan_make(b, &p) &&
      LaunchHcDownPanel32(b, p, stream);
}

extern "C" bool lie_hip_qwen_hc_q4_terminal_down(
    const lie_qwen_hc_down_chain_bindings* b, void* stream) {
  lie_qwen_hc_down_chain_plan p{};
  return b && b->rows == LIE_QWEN_Q4_TERMINAL_ROWS &&
      lie_qwen_hc_down_chain_plan_make(b, &p) && LaunchHcDownPanel32(b, p, stream);
}
#endif
