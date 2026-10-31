// SPDX-License-Identifier: MIT
// The existing C17 owner validates the exact 2048-row envelope and spans.
extern "C" bool lie_qualify_hc_down_packed(
    const lie_qwen_hc_down_chain_bindings *b, unsigned variant, void *stream) {
    lie_qwen_hc_down_chain_plan p{};
    if (variant > 2 || !lie_qwen_hc_down_fixed_surface_plan_make(b, &p)) return false;
    using namespace lie::qwen_hip::hc_down;
    const auto kernel = variant == 0 ? HcDownFixedSurfaceKernel :
        variant == 1 ? HcDownPackedControlKernel : HcDownPackedWideKernel;
    const unsigned token_tile = variant == 2 ? 64u : 32u;
    hipLaunchKernelGGL(kernel, dim3(p.grid_x, b->rows / token_tile),
        dim3(p.threads), 0, static_cast<hipStream_t>(stream),
        static_cast<const std::uint16_t *>(b->weights),
        static_cast<const std::uint16_t *>(b->input), b->activated,
        static_cast<__half *>(b->half));
    return hipGetLastError() == hipSuccess;
}
