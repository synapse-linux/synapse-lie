/* SPDX-License-Identifier: MIT */
#include "lie/hip_qwen_ssm_group8_model.h"
#include "lie/qwen_ssm_component.h"
#include "lie/kernel_plan.h"
#include <stdlib.h>

bool lie_hip_qwen_f16_ssm_variant(bool tile128, const void *weights,
    const void *input, const float *coefficients, const float *history,
    float *qkv, float *convolved, uint32_t rows, uint32_t m, uint32_t k,
    uint32_t channels, uint32_t taps, void *stream) {
    lie_qwen_f16_projection_plan plan;
    /* Share normal C17 shape, checked-span, alias and address eligibility.
     * No model value is read here; AR/tails retain the original entry. */
    if (!lie_qwen_ssm_grid4_fixed_plan(true, tile128, weights, input,
            coefficients, history, qkv, convolved, rows, m, k, channels, taps, &plan))
        return lie_hip_qwen_f16_ssm_variant_retained(tile128, weights, input,
            coefficients, history, qkv, convolved, rows, m, k, channels, taps, stream);
    /* Both eligible arms materialize the same private module. Failure is
     * sticky: no fallback after attempted residency or candidate enqueue. */
    if (!lie_hip_qwen_ssm_group8_resident())
        return false;
    if (lie_kernel_variant_enabled(false, getenv("LIE_DIAG_SSM_GROUP8")))
        return lie_qualify_ssm_grid8(weights, input, coefficients, history,
            qkv, convolved, rows, m, k, channels, taps, stream);
    return lie_hip_qwen_f16_ssm_variant_retained(tile128, weights, input,
        coefficients, history, qkv, convolved, rows, m, k, channels, taps, stream);
}
