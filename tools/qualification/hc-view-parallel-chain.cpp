// SPDX-License-Identifier: MIT
// Identical selected producer/down in both arms; only the view mixer changes.
#include "hc-view-parallel-chain.h"
#include "lie/hip_qwen_hc.h"
#include "lie/hip_qwen_matrix.h"
#include "lie/hip_qwen_f16_projection.h"
extern "C" bool lie_qualify_hc_view_parallel_chain(
    const lie_qwen_hqv_binding* b,bool candidate,void* stream) {
  if (!lie_qwen_hqv_valid(b)) return false;
  const lie_qwen_hc_down_chain_bindings down={
      b->span[LIE_QWEN_HQV_DOWN_W].data,b->span[LIE_QWEN_HQV_NORM_HALF].data,
      static_cast<float*>(b->span[LIE_QWEN_HQV_LOW].data),b->span[LIE_QWEN_HQV_LOW_HALF].data,
      b->span[LIE_QWEN_HQV_DOWN_W].bytes,b->span[LIE_QWEN_HQV_NORM_HALF].bytes,
      b->span[LIE_QWEN_HQV_LOW].bytes,b->span[LIE_QWEN_HQV_LOW_HALF].bytes,b->rows,320,10240,4};
  // A failure never runs a consumer or retries a mutation of residual/injection.
  return lie_hip_qwen_hc_q8_norm_view_register_even_produce(b,1.0e-6f,stream)
      && lie_hip_qwen_hc_down_silu_half(&down,stream)
      && (candidate?lie_hip_qwen_hc_q8_norm_view_mix_parallel(b,stream)
                   :lie_hip_qwen_hc_q8_norm_view_mix(b,stream));
}
