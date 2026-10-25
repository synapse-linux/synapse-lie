// SPDX-License-Identifier: MIT
// Parent ggml/GSQHalo MIT pin/notice stay in the included numerical source.
// Private single-axis epilogue: omit only the unobserved F32 publication.
#include "../../kernels/hip/qwen_flash/hc_down_f16.hip"
#include "hc-down-half-only-probe.h"
namespace lie::qwen_hip::hc_down {
namespace {
__global__ void __launch_bounds__(256,1) HcDownSiluHalfOnlyKernel(
    const std::uint16_t *__restrict__ W,const std::uint16_t *__restrict__ X,
    float *__restrict__ D,const int M,const int K,const int T,
    const int ldw,const int ldx,__half *__restrict__ H,float scale) {
  constexpr int BM=64,BN=32,WTM=16,WTN=16,BK=256,NBUF=1;
#define LIE_HC_DOWN_SILU_HALF 1
#define LIE_HC_DOWN_HALF_ONLY 1
#include "../../kernels/hip/qwen_flash/hc_down_f16_body.inc"
#undef LIE_HC_DOWN_HALF_ONLY
#undef LIE_HC_DOWN_SILU_HALF
}
}
}
extern "C" bool lie_qualify_hc_down_half_only(
    const lie_qwen_hc_down_chain_bindings *b,void *stream) {
  lie_qwen_hc_down_chain_plan p{};
  if(!lie_qwen_hc_down_chain_plan_make(b,&p))return false;
  hipLaunchKernelGGL(lie::qwen_hip::hc_down::HcDownSiluHalfOnlyKernel,
    dim3(p.grid_x,p.grid_y),dim3(p.threads),0,static_cast<hipStream_t>(stream),
    static_cast<const std::uint16_t*>(b->weights),
    static_cast<const std::uint16_t*>(b->input),b->activated,
    320,10240,static_cast<int>(b->rows),10240,10240,
    static_cast<__half*>(b->half),p.scale);
  return hipGetLastError()==hipSuccess;
}
