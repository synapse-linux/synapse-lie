// SPDX-License-Identifier: MIT
// Identical selected producer/down; only the final deferred mixer differs.
#include "hc-register-chain.h"
#include "lie/hip_qwen_hc.h"
#include "lie/hip_qwen_matrix.h"
#include <hip/hip_runtime_api.h>
extern "C" bool lie_qualify_hc_register_chain(const lie_hcr_binding* b,
                                              bool candidate,void* stream) {
  lie_qwen_hc_down_chain_bindings down{};lie_qwen_hmp_binding mix{};
  if(!lie_hcr_down(b,&down)||!lie_hcr_mix(b,&mix))return false;
  // Never enqueue a consumer or retry a partially mutated producer on error.
  return lie_hip_qwen_hc_moe_register_even(&b->producer,1e-6f,stream)
      && hipGetLastError()==hipSuccess
      && lie_hip_qwen_hc_down_silu_half(&down,stream)
      && lie_qualify_hc_register_epilogue(&mix,candidate,stream);
}
