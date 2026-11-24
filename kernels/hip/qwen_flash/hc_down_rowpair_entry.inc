// SPDX-License-Identifier: MIT
// Identical source for the private HIP entry and the CPU launch interceptor.
extern "C" int lie_hip_qwen_hc_down_rowpair(
    const lie_qwen_hc_down_rowpair_binding *binding,
    const lie_qwen_dense_request *request, bool ordinary_decode, void *stream) {
  lie_qwen_hc_down_rowpair_plan plan{};
  if (!lie_qwen_hc_down_rowpair_bind(binding, request, ordinary_decode, &plan))
    return -1;
  hipLaunchKernelGGL(lie::qwen_hip::hc_down_rowpair::HcDownRowPairF16Kernel,
      dim3(plan.grid_x), dim3(plan.threads), 0, static_cast<hipStream_t>(stream),
      static_cast<const __half *>(binding->weights), binding->input, binding->output);
  return hipGetLastError() == hipSuccess ? 0 : -3;
}
