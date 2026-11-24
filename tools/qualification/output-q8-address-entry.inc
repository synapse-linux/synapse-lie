// SPDX-License-Identifier: MIT
// Actual private enqueue shared with the CPU-only recording test.
template<int AddressMode>
static bool OutputQ8AddressEntry(const void *w, const void *x, float *y,
    uint32_t n, uint32_t m, uint32_t k, void *stream) {
  using namespace lie::qwen_hip::f16_projection;
  lie_qwen_f16_projection_plan p{};
  if (!lie_output_q8_binding_plan(w, x, y, n, m, k, &p)) return false;
  hipLaunchKernelGGL((DenseF16OutputQ8AddressKernel<AddressMode>),
      dim3(p.grid_x, p.grid_y), dim3(p.threads), 0, static_cast<hipStream_t>(stream),
      w, static_cast<const __half *>(x), y, static_cast<size_t>(n),
      static_cast<size_t>(m), static_cast<size_t>(k), static_cast<const __half *>(nullptr),
      static_cast<__half *>(nullptr), static_cast<void *>(nullptr),
      static_cast<const float *>(nullptr), static_cast<float *>(nullptr), AttentionProjectionOutput{});
  return hipGetLastError() == hipSuccess;
}
#define LIE_OUTPUT_Q8_ENTRY(name, mode) \
extern "C" bool name(const void *w, const void *x, float *y, \
    uint32_t n, uint32_t m, uint32_t k, void *stream) { \
  return OutputQ8AddressEntry<mode>(w, x, y, n, m, k, stream); \
}
LIE_OUTPUT_Q8_ENTRY(lie_qualify_output_q8_native64, 0)
LIE_OUTPUT_Q8_ENTRY(lie_qualify_output_q8_buffer32, 1)
#undef LIE_OUTPUT_Q8_ENTRY
