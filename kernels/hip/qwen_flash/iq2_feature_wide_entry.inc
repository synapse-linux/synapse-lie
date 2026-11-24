// SPDX-License-Identifier: MIT
// Shared entry; the C17 model caller has already admitted ordinary prefill,
// the original storage/shape and the normal physical 2K..8K scope. This
// address route replaces only that selected producer, never the native tails.
#if ((defined(LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC) && \
      LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC) || \
     (defined(LIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED) && LIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED)) && \
    !defined(LIE_IQ2_FEATURE_ADDRESS_QUALIFICATION)
#if LIE_IQ2_FEATURE_WIDE_TILE_ROWS != 128
#error "IQ2 global32 model delivery requires the normal BN128 producer"
#endif
#if defined(LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC) && LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC
#include <cstdlib>
#endif
#endif
extern "C" bool LIE_FEATURE_ENTRY(const lie_qwen_routed_request*r,
    const lie_qwen_routed_bindings*b,void*opaque){
  lie_qwen_routed_plan p;
  if(!lie_qwen_iq2_feature_wide_plan(r,b,&p)||r->tile_rows!=LIE_IQ2_FEATURE_WIDE_TILE_ROWS)return false;
#if ((defined(LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC) && \
      LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC) || \
     (defined(LIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED) && LIE_QWEN_IQ2_WEIGHT_GLOBAL32_ENABLED)) && \
    !defined(LIE_IQ2_FEATURE_ADDRESS_QUALIFICATION)
#if defined(LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC) && LIE_QWEN_IQ2_WEIGHT_GLOBAL32_MODEL_DIAGNOSTIC
  static const bool global32=lie_qwen_iq2_commit_enabled(false,
      std::getenv("LIE_DIAG_IQ2_WEIGHT_GLOBAL32"));
#else
  // Normal delivery never reads a private environment override. C17 owns the
  // qualified default; the existing caller still owns phase/context admission.
  static const bool global32=lie_qwen_iq2_commit_enabled(true,nullptr);
#endif
  // Once chosen, propagate failure. Never retry the native producer.
  if(global32)return lie_hip_qwen_iq2_weight_global32(r,b,opaque);
#endif
  using namespace lie::qwen_hip::routed;
  hipLaunchKernelGGL((RoutedIq2FeatureWideKernel<LIE_IQ2_FEATURE_WIDE_TILE_ROWS>),
      dim3(p.grid.x,p.grid.y,p.grid.z),dim3(p.grid.threads),0,
      static_cast<hipStream_t>(opaque),b->weights,static_cast<const __half*>(b->input),
      b->tiles,b->bounds,b->rows_in,b->rows_out,nullptr,static_cast<float*>(b->output),
      nullptr,r->m,r->k,b->up);
  return !p.last_error_query||hipGetLastError()==hipSuccess;
}
