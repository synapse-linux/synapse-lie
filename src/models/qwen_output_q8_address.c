/* SPDX-License-Identifier: MIT */
#include "lie/qwen_output_q8_address.h"

bool lie_qwen_output_q8_buffer_plan(bool qualified, const void *weights,
    const void *input, const void *output, size_t rows, size_t m, size_t k,
    lie_qwen_f16_projection_plan *out) {
    lie_qwen_f16_projection_plan p;
    if (!qualified || rows != 2048 || m != LIE_OUTPUT_Q8_M ||
        k != LIE_OUTPUT_Q8_K || !out ||
        !lie_output_q8_binding_plan(weights, input, output, (uint32_t)rows,
                                   (uint32_t)m, (uint32_t)k, &p)) return false;
    const uintptr_t w = (uintptr_t)weights, x = (uintptr_t)input, y = (uintptr_t)output;
    const size_t wb = LIE_OUTPUT_Q8_BYTES, xb = rows * k * 2, yb = rows * m * 4;
    if ((w < x + xb && x < w + wb) || (w < y + yb && y < w + wb) ||
        (x < y + yb && y < x + xb)) return false;
    *out = p;
    return true;
}
