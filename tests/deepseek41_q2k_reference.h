/* SPDX-License-Identifier: MIT */
#ifndef LIE_TEST_DEEPSEEK41_Q2K_REFERENCE_H
#define LIE_TEST_DEEPSEEK41_Q2K_REFERENCE_H
#include "lie/status.h"
#include <stddef.h>
#include <stdint.h>

/* Test-only scalar GGUF Q2_K decoder. Encoded blocks use the standard 84-byte
 * layout; width must be a positive multiple of 256. Output is row-major F32,
 * must be disjoint from the input bytes, and is unchanged on refusal. This is
 * an arithmetic oracle only: it does not load model weights or execute MoE. */
lie_status lie_deepseek41_q2k_dequantize_reference(
    const uint8_t *encoded, size_t encoded_bytes, uint32_t width,
    float *output, size_t output_count, lie_error *error);
#endif
