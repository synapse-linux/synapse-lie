/* SPDX-License-Identifier: MIT */
#ifndef LIE_TEST_DEEPSEEK41_IQ2XXS_REFERENCE_H
#define LIE_TEST_DEEPSEEK41_IQ2XXS_REFERENCE_H
#include "lie/status.h"
#include <stddef.h>
#include <stdint.h>

/* Test-only scalar GGUF IQ2_XXS block decoder. Encoded blocks use the standard
 * 66-byte layout and width must be a positive multiple of 256. Output is
 * row-major F32, disjoint from encoded input, and unchanged on refusal. This
 * is an arithmetic reference; it does not read model weights or execute MoE. */
lie_status lie_deepseek41_iq2xxs_dequantize_reference(
    const uint8_t *encoded, size_t encoded_bytes, uint32_t width,
    float *output, size_t output_count, lie_error *error);
#endif
