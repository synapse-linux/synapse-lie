// SPDX-License-Identifier: MIT
// Private stage-width qualification. No production selector or math override.
// The included parent retains the ggml/GSQHalo pin and full MIT notice.
#define LIE_QWEN_HC_DOWN_TEMPLATE_ONLY 1
#define LIE_QWEN_HC_DOWN_CHAIN_ENABLED 1
#include "../../kernels/hip/qwen_flash/hc_down_f16.hip"
#include "hc-down-stage-probe.h"

extern "C" bool lie_qualify_hc_down_stage128(
    const lie_qwen_hc_down_chain_bindings* b, void* stream) {
  lie_qwen_hc_down_chain_plan p{};
  if (!lie_qwen_hc_down_chain_plan_make(b, &p)) return false;
  // Original 64-feature/32-token output tile, one shared buffer and K16 chains.
  // BK128 cuts staged operands/prefetch slots but adds stage barriers.
  hipLaunchKernelGGL(
      (lie::qwen_hip::hc_down::HcDownSiluHalfKernel<64,32,16,16,128,1>),
      dim3(p.grid_x, p.grid_y), dim3(p.threads), 0,
      static_cast<hipStream_t>(stream),
      static_cast<const std::uint16_t*>(b->weights),
      static_cast<const std::uint16_t*>(b->input), b->activated,
      320, 10240, static_cast<int>(b->rows), 10240, 10240,
      static_cast<__half*>(b->half), p.scale);
  return hipGetLastError() == hipSuccess;
}
