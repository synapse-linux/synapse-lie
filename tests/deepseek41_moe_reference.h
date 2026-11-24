/* SPDX-License-Identifier: MIT */
#ifndef LIE_TEST_DEEPSEEK41_MOE_REFERENCE_H
#define LIE_TEST_DEEPSEEK41_MOE_REFERENCE_H
#include "lie/status.h"
#include <stddef.h>
#include <stdint.h>
/* Test-only F32 operation oracle. Weight arrays are already dequantized and
 * row-major as [expert][output row][input column]. It intentionally does not
 * implement IQ2_XXS/Q2_K decoding, Q8_K quantization, or a product caller. */
typedef struct {
    uint32_t input_width,expert_width,output_width,experts,top_k;
    float swiglu_clamp;
    const float *input;size_t input_count;
    const int32_t *selected;size_t selected_count;
    const float *route_weights;size_t route_weight_count;
    const float *gate_weights;size_t gate_weight_count;
    const float *up_weights;size_t up_weight_count;
    const float *down_weights;size_t down_weight_count;
    float *gate;size_t gate_count;
    float *up;size_t up_count;
    float *mid;size_t mid_count;
    float *down;size_t down_count;
    float *output;size_t output_count;
} lie_deepseek41_moe_reference_args;
/* One-token routed MoE reference following the pinned F32 gate/up/SwiGLU,
 * route-weight-before-down and route-order sum semantics. All output buffers
 * must be disjoint from inputs and each other. Refusal leaves outputs unchanged. */
lie_status lie_deepseek41_moe_f32_reference(
    const lie_deepseek41_moe_reference_args *,lie_error *);
#endif
