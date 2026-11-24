/* SPDX-License-Identifier: MIT */
#ifndef LIE_TEST_DEEPSEEK41_Q8K_REFERENCE_H
#define LIE_TEST_DEEPSEEK41_Q8K_REFERENCE_H
#include "lie/status.h"
#include <stddef.h>
#include <stdint.h>

#define LIE_DEEPSEEK41_Q8K_BLOCK_VALUES 256u
#define LIE_DEEPSEEK41_Q8K_GROUP_VALUES 16u
#define LIE_DEEPSEEK41_Q8K_GROUPS 16u

typedef struct {
    float d;
    int8_t qs[LIE_DEEPSEEK41_Q8K_BLOCK_VALUES];
    int16_t bsums[LIE_DEEPSEEK41_Q8K_GROUPS];
} lie_deepseek41_q8k_block;

/* Test-only scalar Q8_K activation quantizer and IQ2_XXS/Q2_K dot references.
 * Weight inputs are synthetic GGUF blocks; Q8_K is the bounded activation
 * block used by the pinned routed-MoE algorithm. No product dispatch occurs. */
lie_status lie_deepseek41_q8k_quantize_reference(
    const float *input, size_t input_count, uint32_t width,
    lie_deepseek41_q8k_block *output, size_t output_blocks, lie_error *error);
lie_status lie_deepseek41_iq2xxs_q8k_dot_reference(
    const uint8_t *weights, size_t weight_bytes,
    const lie_deepseek41_q8k_block *activation, size_t activation_blocks,
    uint32_t width, float *output, lie_error *error);
lie_status lie_deepseek41_q2k_q8k_dot_reference(
    const uint8_t *weights, size_t weight_bytes,
    const lie_deepseek41_q8k_block *activation, size_t activation_blocks,
    uint32_t width, float *output, lie_error *error);

#endif
