// SPDX-License-Identifier: MIT
// Qualification-only sequence of actual selected numerical entries. All
// geometry/span/alias validation remains in the existing C17 owners.
#include "hc-q8-register-even-chain.h"
#include "lie/hip_qwen_matrix.h"
#include "lie/hip_qwen_hc.h"
#include "lie/hip_qwen_f16_projection.h"
#include <hip/hip_runtime.h>

extern "C" bool lie_qualify_hc_q8_register_even_chain(
    const lie_qwen_hqv_binding *b, bool candidate, void *stream) {
  if (!lie_qwen_hqv_valid(b)) return false;
  const lie_qwen_hc_down_chain_bindings down = {
      b->span[LIE_QWEN_HQV_DOWN_W].data,
      b->span[LIE_QWEN_HQV_NORM_HALF].data,
      static_cast<float *>(b->span[LIE_QWEN_HQV_LOW].data),
      b->span[LIE_QWEN_HQV_LOW_HALF].data,
      b->span[LIE_QWEN_HQV_DOWN_W].bytes,
      b->span[LIE_QWEN_HQV_NORM_HALF].bytes,
      b->span[LIE_QWEN_HQV_LOW].bytes,
      b->span[LIE_QWEN_HQV_LOW_HALF].bytes, b->rows, 320, 10240, 4};
  // Match the host validation/launch path in both arms. Calling the legacy
  // production wrapper in only the control would repeat its C17 validation
  // and contaminate a small numerical-kernel delta with unequal host work.
  auto f = [&](unsigned i) { return static_cast<float *>(b->span[i].data); };
  float *res=f(LIE_QWEN_HQV_RES), *normal=f(LIE_QWEN_HQV_NORMAL),
        *next=f(LIE_QWEN_HQV_NEXT), *scales=f(LIE_QWEN_HQV_SCALES);
  const float *block=f(LIE_QWEN_HQV_BLOCK), *inject=f(LIE_QWEN_HQV_INJECT),
              *gamma=f(LIE_QWEN_HQV_GAMMA), *weights=f(LIE_QWEN_HQV_NEXT_W);
  void *half=b->span[LIE_QWEN_HQV_NORM_HALF].data;
  unsigned parts=3,hidden=2560;
  float eps=1.0e-6f;
  void *args[]={&res,&block,&inject,&parts,&gamma,&normal,&half,&hidden,
                &eps,&weights,&next,&scales};
  const auto st=static_cast<hipStream_t>(stream);
  const auto launched=hipLaunchKernel(lie_qualify_hc_q8_register_even_function(candidate),
      dim3(b->rows),dim3(256),args,0,st);
  // Short-circuit failure: never enqueue a consumer or retry a producer on
  // residual/injection state that may already have been changed.
  return launched==hipSuccess && hipGetLastError()==hipSuccess
      && lie_hip_qwen_hc_down_silu_half(&down, stream)
      && lie_hip_qwen_hc_q8_norm_view_mix(b, stream);
}
