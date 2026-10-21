// SPDX-License-Identifier: MIT
// Final shared-stage retirement over the selected HC-down numerical body.
// ggml/GSQHalo provenance and full MIT notice are retained by the included file.
#define LIE_QWEN_HC_DOWN_TEMPLATE_ONLY 1
#include "hc_down_f16.hip"
#undef LIE_QWEN_HC_DOWN_TEMPLATE_ONLY

#if !defined(LIE_QWEN_HC_DOWN_RETIRE_DIAGNOSTIC) || !LIE_QWEN_HC_DOWN_RETIRE_DIAGNOSTIC
#error "The final-stage diagnostic must be explicitly compiled"
#endif

namespace lie::qwen_hip::hc_down {
namespace {
template<int BM=64,int BN=32,int WTM=16,int WTN=16,int BK=256,int NBUF=1>
__global__ void __launch_bounds__(256,1) HcDownSiluHalfRetiredKernel(
    const std::uint16_t* __restrict__ W,const std::uint16_t* __restrict__ X,
    float* __restrict__ D,const int M,const int K,const int T,
    const int ldw,const int ldx,__half* __restrict__ H,float scale) {
#define LIE_HC_DOWN_SILU_HALF 1
#define LIE_HC_DOWN_RETIRE_FINAL 1
#include "hc_down_f16_body.inc"
#undef LIE_HC_DOWN_RETIRE_FINAL
#undef LIE_HC_DOWN_SILU_HALF
}
}  // namespace
}  // namespace lie::qwen_hip::hc_down

extern "C" bool lie_hip_qwen_hc_down_silu_half_retired(
    const lie_qwen_hc_down_chain_bindings* b,void* stream) {
  lie_qwen_hc_down_chain_plan p{};
  if(!lie_qwen_hc_down_chain_plan_make(b,&p))return false;
  hipLaunchKernelGGL((lie::qwen_hip::hc_down::HcDownSiluHalfRetiredKernel<>),
    dim3(p.grid_x,p.grid_y),dim3(p.threads),0,static_cast<hipStream_t>(stream),
    static_cast<const std::uint16_t*>(b->weights),
    static_cast<const std::uint16_t*>(b->input),b->activated,320,10240,
    static_cast<int>(b->rows),10240,10240,static_cast<__half*>(b->half),p.scale);
  return hipGetLastError()==hipSuccess;
}
