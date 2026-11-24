// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// IQ2 prefill arithmetic/staging derived from routed.hpp at f783fedb plus
// retained LIE fixes. See third_party/gufo-NOTICE. This private adaptation
// changes paired projection ownership, not storage/precision/K order.
#include "iq2-paired-wave-probe.h"
#if !defined(LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC) || !LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC
#error "Private IQ2 paired-wave numerical qualification only"
#endif
#if LIE_IQ2_PAIRED_WAVE_TILE_ROWS != 64 && LIE_IQ2_PAIRED_WAVE_TILE_ROWS != 128
#error "Only reached IQ2 BN64 and BN128 are supported"
#endif
#define LIE_QWEN_ROUTED_TEMPLATE_ONLY 1
#include "../../kernels/hip/qwen_flash/routed.hpp"
#undef LIE_QWEN_ROUTED_TEMPLATE_ONLY

namespace lie::qwen_hip::routed {
template<int BN>
__launch_bounds__(128) __global__ void RoutedIq2PairedWaveKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    const std::int32_t* __restrict__ tiles,
    const std::int32_t* __restrict__ pad_bounds,
    const std::int32_t* __restrict__ rows_in,
    const std::int32_t* __restrict__ rows_out,
    const float* __restrict__ swiglu_gate, float* __restrict__ out,
    __half* __restrict__ out_half, std::size_t input_m, std::size_t input_k,
    const void* __restrict__ w_up) {
  static_assert(BN==64 || BN==128);
  constexpr int M=640,K=2560,Rows=64,CombinedRows=128,Threads=128;
  #include "iq2-paired-owner-body.inc"
}
} // namespace lie::qwen_hip::routed

#if LIE_IQ2_PAIRED_WAVE_TILE_ROWS == 64
#define LIE_PAIRED_ENTRY lie_hip_qwen_iq2_paired_wave64
#else
#define LIE_PAIRED_ENTRY lie_hip_qwen_iq2_paired_wave128
#endif
extern "C" bool LIE_PAIRED_ENTRY(const lie_qwen_routed_request*r,
    const lie_qwen_routed_bindings*b,void*opaque){
  lie_qwen_routed_plan p;
  if(!lie_iq2_paired_wave_plan(r,b,&p)||r->tile_rows!=LIE_IQ2_PAIRED_WAVE_TILE_ROWS)return false;
  using namespace lie::qwen_hip::routed;
  hipLaunchKernelGGL((RoutedIq2PairedWaveKernel<LIE_IQ2_PAIRED_WAVE_TILE_ROWS>),
      dim3(p.grid.x,p.grid.y,p.grid.z),dim3(p.grid.threads),0,
      static_cast<hipStream_t>(opaque),b->weights,static_cast<const __half*>(b->input),
      b->tiles,b->bounds,b->rows_in,b->rows_out,nullptr,static_cast<float*>(b->output),
      nullptr,r->m,r->k,b->up);
  return !p.last_error_query||hipGetLastError()==hipSuccess;
}
#undef LIE_PAIRED_ENTRY
