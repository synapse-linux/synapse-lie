// SPDX-License-Identifier: MIT
// Private tile qualification; no production selector or arithmetic override.
// ggml/GSQHalo parent pin and MIT notice are retained in the included source.
#define LIE_QWEN_HC_DOWN_TEMPLATE_ONLY 1
#define LIE_QWEN_HC_DOWN_CHAIN_ENABLED 1
#include "../../kernels/hip/qwen_flash/hc_down_f16.hip"
#include "hc-down-tile-probe.h"

extern "C" bool lie_qualify_hc_down_tile32x64(
    const lie_qwen_hc_down_chain_bindings* b, void* stream) {
  lie_qwen_hc_down_chain_plan p{};
  if (!lie_qwen_hc_down_chain_plan_make(b, &p)) return false;
  // BM is output features, BN is tokens. Preserve BK256, one buffer,
  // eight waves, both ordered K16/F32 chains and the current epilogue.
  hipLaunchKernelGGL(
      (lie::qwen_hip::hc_down::HcDownSiluHalfKernel<32,64,16,16,256,1>),
      dim3(10, (b->rows + 63) / 64), dim3(p.threads), 0,
      static_cast<hipStream_t>(stream),
      static_cast<const std::uint16_t*>(b->weights),
      static_cast<const std::uint16_t*>(b->input), b->activated,
      320, 10240, static_cast<int>(b->rows), 10240, 10240,
      static_cast<__half*>(b->half), p.scale);
  return hipGetLastError() == hipSuccess;
}
