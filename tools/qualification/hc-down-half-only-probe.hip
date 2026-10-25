// SPDX-License-Identifier: MIT
// The model and component share the exact same private numerical entry.
#define LIE_QWEN_HC_DOWN_HALF_ONLY_DIAGNOSTIC 1
#include "../../kernels/hip/qwen_flash/hc_down_f16.hip"
#include "hc-down-half-only-probe.h"
extern "C" bool lie_qualify_hc_down_half_only(
    const lie_qwen_hc_down_chain_bindings *b,void *stream) {
  return lie_hip_qwen_hc_down_half_only(b,stream);
}
