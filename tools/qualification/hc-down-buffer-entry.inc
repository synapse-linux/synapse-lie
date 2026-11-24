// SPDX-License-Identifier: MIT
// Borrow the existing C17 eligibility/span owner; no new model admission.
extern "C" bool lie_qualify_hc_down_buffer(
    const lie_qwen_hc_down_chain_bindings *b, unsigned variant, void *stream) {
    lie_qwen_hc_down_chain_plan p{};
    if (variant > 1 || !lie_qwen_hc_down_fixed_surface_plan_make(b, &p)) return false;
    using namespace lie::qwen_hip::hc_down;
    const auto kernel = variant ? HcDownBufferKernel : HcDownFixedSurfaceKernel;
    hipLaunchKernelGGL(kernel, dim3(p.grid_x, p.grid_y), dim3(p.threads), 0,
        static_cast<hipStream_t>(stream),
        static_cast<const std::uint16_t *>(b->weights),
        static_cast<const std::uint16_t *>(b->input), b->activated,
        static_cast<__half *>(b->half));
    return hipGetLastError() == hipSuccess;
}
