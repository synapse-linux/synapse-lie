// SPDX-License-Identifier: MIT
// Shared production enqueue; numerical selection remains with the C17 owner.
#if defined(LIE_QWEN_HC_MOE_ISSUE_FENCE_ENABLED) && LIE_QWEN_HC_MOE_ISSUE_FENCE_ENABLED && \
    defined(LIE_QWEN_HC_MOE_ISSUE_FENCE_MODEL_DIAGNOSTIC) && LIE_QWEN_HC_MOE_ISSUE_FENCE_MODEL_DIAGNOSTIC
#error "HC issue-fence normal and diagnostic policies are mutually exclusive"
#endif
#if defined(LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC) && LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC
#if !defined(LIE_QWEN_HC_MOE_ISSUE_FENCE_ENABLED) || !LIE_QWEN_HC_MOE_ISSUE_FENCE_ENABLED
#error "HC balanced qualification requires the selected issue-fence parent"
#endif
#if defined(LIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC) && LIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC
#error "HC balanced and register-even diagnostic policies are mutually exclusive"
#endif
#endif
template<class Kernel, class... Inputs>
static bool HcMoeNextEnqueue(const lie_qwen_hc_moe_next_binding *b, float eps,
                             void *stream_handle, Kernel kernel, Inputs... inputs) {
  if (!lie_qwen_hc_moe_next_plan(b) || eps != 1.0e-6f) return false;
  const auto f = [&](unsigned i) { return static_cast<float*>(b->buffer[i].data); };
  hipLaunchKernelGGL(kernel, dim3(b->rows), dim3(256), 0,
      static_cast<hipStream_t>(stream_handle),
      f(LIE_QWEN_HMN_RES),
      static_cast<const __half*>(b->buffer[LIE_QWEN_HMN_EXPERT].data),
      f(LIE_QWEN_HMN_WEIGHTS), f(LIE_QWEN_HMN_SHARED), f(LIE_QWEN_HMN_GATE),
      b->gate_stride, b->used, f(LIE_QWEN_HMN_INJECT), b->parts,
      f(LIE_QWEN_HMN_GAMMA), f(LIE_QWEN_HMN_SCALES), b->hidden, eps,
      static_cast<__half*>(b->buffer[LIE_QWEN_HMN_HALF].data),
      f(LIE_QWEN_HMN_NEXT_W), f(LIE_QWEN_HMN_NEXT), inputs...);
  return true;
}

extern "C" bool lie_hip_qwen_hc_moe_next_inject(
    const lie_qwen_hc_moe_next_binding *b, float eps, void *stream_handle) {
  return HcMoeNextEnqueue(b,eps,stream_handle,HcMoeHalfNextInjectKernel);
}

#if defined(LIE_QWEN_HC_Q4_RESIDUAL_ENABLED) && LIE_QWEN_HC_Q4_RESIDUAL_ENABLED && \
    defined(LIE_QWEN_HC_MOE_ISSUE_FENCE_ENABLED) && LIE_QWEN_HC_MOE_ISSUE_FENCE_ENABLED
extern "C" bool lie_hip_qwen_hc_moe_half_resume(
    const lie_qwen_hc_moe_next_binding *b, lie_qwen_hc_moe_next_buffer prior_row,
    lie_qwen_hc_moe_next_buffer prior_weights, float eps, void *stream_handle) {
  if (!lie_qwen_hc_moe_half_resume_plan(b, prior_row, prior_weights)) return false;
  return HcMoeNextEnqueue(b, eps, stream_handle, HcMoeHalfResidualResume,
      static_cast<const float*>(prior_row.data), static_cast<const float*>(prior_weights.data)) &&
      hipGetLastError() == hipSuccess;
}
#endif

#if (defined(LIE_QWEN_HC_REGISTER_EVEN_ENABLED) && LIE_QWEN_HC_REGISTER_EVEN_ENABLED) || \
    (defined(LIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC) && LIE_QWEN_HC_REGISTER_EVEN_DIAGNOSTIC)
extern "C" bool lie_hip_qwen_hc_moe_register_even(
    const lie_qwen_hc_moe_next_binding *b, float eps, void *stream_handle) {
#if (defined(LIE_QWEN_HC_MOE_ISSUE_FENCE_MODEL_DIAGNOSTIC) && LIE_QWEN_HC_MOE_ISSUE_FENCE_MODEL_DIAGNOSTIC) || \
    (defined(LIE_QWEN_HC_MOE_ISSUE_FENCE_ENABLED) && LIE_QWEN_HC_MOE_ISSUE_FENCE_ENABLED)
#if defined(LIE_QWEN_HC_MOE_ISSUE_FENCE_MODEL_DIAGNOSTIC) && LIE_QWEN_HC_MOE_ISSUE_FENCE_MODEL_DIAGNOSTIC
  // Private matched-binary qualification only. Read once, before any graph
  // capture; both arms retain the same C17 selector and loaded device module.
  static const bool issue_fence=lie_kernel_variant_enabled(
      true,std::getenv("LIE_DIAG_HC_MOE_ISSUE_FENCE"));
#else
  // Set only by a qualified architecture-specific build. No environment read
  // or public option changes the production policy after graph capture.
  constexpr bool issue_fence=true;
#endif
#if defined(LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC) && LIE_QWEN_HC_MOE_BALANCED_MODEL_DIAGNOSTIC
  // Private same-image comparison. Resolve once before graph capture; model
  // acceptance must precede normal automatic admission.
  static const bool balanced=lie_kernel_variant_enabled(
      true,std::getenv("LIE_DIAG_HC_MOE_BALANCED"));
  const auto variant=lie_qwen_hc_moe_balanced_select(b,balanced&&issue_fence);
  if (variant==LIE_QWEN_HMN_VARIANT_BALANCED_PREPARE)
    return HcMoeNextEnqueue(b,eps,stream_handle,HcMoeBalancedPrepareKernel);
#else
  const auto variant=lie_qwen_hc_moe_register_even_select(b,issue_fence);
#endif
  if (variant==LIE_QWEN_HMN_VARIANT_REFUSED) return false;
  if (variant==LIE_QWEN_HMN_VARIANT_ISSUE_FENCE)
    return HcMoeNextEnqueue(b,eps,stream_handle,HcMoeHalfIssueFenceKernel);
#else
  if (!lie_qwen_hc_moe_register_even_shape(b)) return false;
#endif
  // Refusal precedes enqueue; accepted work retains the owner's HIP checks.
  return HcMoeNextEnqueue(b,eps,stream_handle,HcMoeHalfRegisterEvenKernel);
}
#endif
