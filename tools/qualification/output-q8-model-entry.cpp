// SPDX-License-Identifier: MIT
// Private direct C ABI entry: both arms share one immutable GPU module.
#include "lie/qwen_output_q8_address.h"
#include "lie/kernel_plan.h"
#include <cstdlib>

extern "C" bool lie_hip_qwen_dense_f16_retained(const void *, const void *, float *,
    size_t, size_t, size_t, void *);
extern "C" bool lie_qualify_output_q8_buffer32(const void *, const void *, float *,
    uint32_t, uint32_t, uint32_t, void *);

extern "C" bool lie_hip_qwen_dense_f16(const void *w, const void *x, float *y,
    size_t rows, size_t m, size_t k, void *stream) {
    static const bool qualified = lie_kernel_variant_enabled(
        false, std::getenv("LIE_DIAG_OUTPUT_Q8_BUFFER"));
    lie_qwen_f16_projection_plan plan{};
    if (lie_qwen_output_q8_buffer_plan(qualified, w, x, y, rows, m, k, &plan))
        return lie_qualify_output_q8_buffer32(w, x, y, static_cast<uint32_t>(rows),
            static_cast<uint32_t>(m), static_cast<uint32_t>(k), stream);
    return lie_hip_qwen_dense_f16_retained(w, x, y, rows, m, k, stream);
}
