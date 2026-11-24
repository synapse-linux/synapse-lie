// SPDX-License-Identifier: MIT
// Same producer/injection/down objects; only the compile-time mixer pair differs.
#include "hc-local-chain.h"
#include "lie/hip_qwen_hc.h"
#include "lie/hip_qwen_matrix.h"
#include <hip/hip_runtime_api.h>
extern "C" bool lie_qualify_hc_local_chain(const lie_hcr_binding *b,
                                           unsigned arm,void *stream) {
  if(arm>1)return false;
  lie_qwen_hc_down_chain_bindings down{};lie_qwen_hmp_binding mix{};
  if(!lie_hcr_down(b,&down)||!lie_hcr_mix(b,&mix))return false;
  return lie_hip_qwen_hc_moe_register_even(&b->producer,1e-6f,stream)
      && hipGetLastError()==hipSuccess
      && lie_hip_qwen_hc_down_silu_half(&down,stream)
      && lie_qualify_hc_local_chains(&mix,arm?LIE_HCL_LOCAL:LIE_HCL_CONTROL_ARM,stream);
}
