/* SPDX-License-Identifier: MIT */
#include "lie/hip_qwen_output_complete_tile_model.h"
#include "lie/qwen_output_q8_address.h"
#include "lie/kernel_plan.h"
#include <stdlib.h>

bool lie_hip_qwen_dense_f16(const void *weights, const void *input, float *output,
    size_t rows, size_t m, size_t k, void *stream) {
    lie_qwen_f16_projection_plan plan;
    /* Reuse the existing C17 exact-shape, alignment, non-overlap and checked
     * address-span owner. Its historical buffer name does not select a load
     * format here: R683 uses the original global Q8_0 packet addresses. */
    if (!lie_qwen_output_q8_buffer_plan(true, weights, input, output,
            rows, m, k, &plan))
        return lie_hip_qwen_dense_f16_retained(weights, input, output, rows, m, k, stream);
    /* Equal lazy-module residency in both eligible arms. No launch on failure,
     * no fallback after an attempted candidate, and no query in AR/tails. */
    if (!lie_hip_qwen_output_complete_tile_resident())
        return false;
    if (lie_kernel_variant_enabled(false, getenv("LIE_DIAG_OUTPUT_COMPLETE_TILE")))
        return lie_qualify_output_fixed(weights, input, output,
            (uint32_t)rows, (uint32_t)m, (uint32_t)k, 2, stream);
    return lie_hip_qwen_dense_f16_retained(weights, input, output, rows, m, k, stream);
}
