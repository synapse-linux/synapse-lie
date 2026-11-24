// SPDX-License-Identifier: MIT
// Private HC token-width experiment. The included source retains the original
// ggml/GSQHalo MIT license and pin; no copied arithmetic or normal selector.
#define LIE_QWEN_HC_DOWN_TEMPLATE_ONLY 1
#define LIE_QWEN_HC_DOWN_CHAIN_ENABLED 1
#include "../../kernels/hip/qwen_flash/hc_down_f16.hip"
#include "hc-down-tokens-probe.h"

extern "C" bool lie_qualify_hc_down_tokens64(
    const lie_qwen_hc_down_chain_bindings* b, void* stream) {
  lie_qwen_hc_down_chain_plan p{};
  if (!lie_qwen_hc_down_chain_plan_make(b, &p)) return false;
  // Four feature waves by two token waves. Each token wave owns two adjacent
  // 16-token fragments. BK128 retains both ordered K16/F32 chains; one LDS
  // buffer holds the larger output tile without exceeding the native LDS.
  hipLaunchKernelGGL(
      (lie::qwen_hip::hc_down::HcDownSiluHalfKernel<64,64,16,32,128,1>),
      dim3(p.grid_x, (b->rows + 63) / 64), dim3(p.threads), 0,
      static_cast<hipStream_t>(stream),
      static_cast<const std::uint16_t*>(b->weights),
      static_cast<const std::uint16_t*>(b->input), b->activated,
      320, 10240, static_cast<int>(b->rows), 10240, 10240,
      static_cast<__half*>(b->half), p.scale);
  return hipGetLastError() == hipSuccess;
}
