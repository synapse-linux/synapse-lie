// SPDX-License-Identifier: MIT
// The real HIP entry and the CPU enqueue recorder include these same bytes.
extern "C" bool lie_qualify_hc_down_panel_pair(
    const lie_qwen_hc_down_chain_bindings *binding, unsigned variant, void *stream) {
    lie_qwen_hc_down_chain_plan plan{};
    if (!lie_hcd_panel_plan_make(binding, variant, &plan)) return false;
    using namespace lie::qwen_hip::hc_down;
    const auto launch = [&](auto kernel) {
        hipLaunchKernelGGL(kernel, dim3(plan.grid_x, plan.grid_y), dim3(plan.threads),
            0, static_cast<hipStream_t>(stream),
            static_cast<const std::uint16_t *>(binding->weights),
            static_cast<const std::uint16_t *>(binding->input), binding->activated,
            static_cast<__half *>(binding->half));
    };
    if (variant == LIE_HCD_PANEL_NATIVE) launch(HcDownFixedSurfaceKernel);
    else launch(HcDownPanelPairKernel);
    return hipGetLastError() == hipSuccess;
}
