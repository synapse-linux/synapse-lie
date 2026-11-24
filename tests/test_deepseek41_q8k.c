/* SPDX-License-Identifier: MIT */
#include "deepseek41_q8k_reference.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static void store_u16_le(uint8_t *p, uint16_t value) {
    p[0] = (uint8_t)value;
    p[1] = (uint8_t)(value >> 8u);
}

static void store_u32_le(uint8_t *p, uint32_t value) {
    p[0] = (uint8_t)value;
    p[1] = (uint8_t)(value >> 8u);
    p[2] = (uint8_t)(value >> 16u);
    p[3] = (uint8_t)(value >> 24u);
}

static void test_q8_quantizer(void) {
    float input[256] = {0};
    lie_deepseek41_q8k_block block;
    memset(&block, 0xa5, sizeof(block));
    assert(lie_deepseek41_q8k_quantize_reference(
        input, 256u, 256u, &block, 1u, NULL) == LIE_OK);
    assert(block.d == 0.0f);
    for (uint32_t i = 0; i < 256u; ++i) assert(block.qs[i] == 0);
    for (uint32_t i = 0; i < 16u; ++i) assert(block.bsums[i] == 0);

    input[0] = 1.0f;
    assert(lie_deepseek41_q8k_quantize_reference(
        input, 256u, 256u, &block, 1u, NULL) == LIE_OK);
    assert(block.d == -1.0f / 127.0f);
    assert(block.qs[0] == -127);
    for (uint32_t i = 1; i < 256u; ++i) assert(block.qs[i] == 0);
    assert(block.bsums[0] == -127);
    for (uint32_t i = 1; i < 16u; ++i) assert(block.bsums[i] == 0);

    lie_deepseek41_q8k_block original = block;
    input[200] = NAN;
    assert(lie_deepseek41_q8k_quantize_reference(
        input, 256u, 256u, &block, 1u, NULL) == LIE_INVALID);
    assert(memcmp(&block, &original, sizeof(block)) == 0);
    input[200] = 0.0f;
    assert(lie_deepseek41_q8k_quantize_reference(
        input, 255u, 256u, &block, 1u, NULL) == LIE_INVALID);
    assert(memcmp(&block, &original, sizeof(block)) == 0);
    assert(lie_deepseek41_q8k_quantize_reference(
        input, 256u, 255u, &block, 1u, NULL) == LIE_INVALID);
    assert(memcmp(&block, &original, sizeof(block)) == 0);

    union { max_align_t alignment; unsigned char bytes[1024]; } alias = {0};
    assert(lie_deepseek41_q8k_quantize_reference(
        (const float *)(const void *)alias.bytes, 256u, 256u,
        (lie_deepseek41_q8k_block *)(void *)alias.bytes, 1u, NULL) == LIE_INVALID);
}

static void test_iq2xxs_q8k_dot(void) {
    float input[256] = {0};
    input[0] = 1.0f;
    lie_deepseek41_q8k_block activation;
    assert(lie_deepseek41_q8k_quantize_reference(
        input, 256u, 256u, &activation, 1u, NULL) == LIE_OK);
    uint8_t weights[66] = {0};
    store_u16_le(weights, UINT16_C(0x3c00)); /* IQ2_XXS d = 1 */
    float output = 99.0f;
    assert(lie_deepseek41_iq2xxs_q8k_dot_reference(
        weights, sizeof(weights), &activation, 1u, 256u, &output, NULL) == LIE_OK);
    assert(fabsf(output - 1.0f) < 1.0e-6f);

    /* Sign index one negates lane 0; the high nibble raises group scale to 3. */
    store_u32_le(weights + 2u + 4u, UINT32_C(0x10000001));
    assert(lie_deepseek41_iq2xxs_q8k_dot_reference(
        weights, sizeof(weights), &activation, 1u, 256u, &output, NULL) == LIE_OK);
    assert(fabsf(output + 3.0f) < 1.0e-6f);

    const float original = output;
    assert(lie_deepseek41_iq2xxs_q8k_dot_reference(
        weights, sizeof(weights) - 1u, &activation, 1u, 256u, &output, NULL) == LIE_INVALID);
    assert(output == original);
    assert(lie_deepseek41_iq2xxs_q8k_dot_reference(
        weights, sizeof(weights), &activation, 0u, 256u, &output, NULL) == LIE_INVALID);
    assert(output == original);
    lie_deepseek41_q8k_block corrupt = activation;
    ++corrupt.bsums[0];
    assert(lie_deepseek41_iq2xxs_q8k_dot_reference(
        weights, sizeof(weights), &corrupt, 1u, 256u, &output, NULL) == LIE_INVALID);
    assert(output == original);
}

static void test_q2k_q8k_dot(void) {
    float input[256] = {0};
    input[0] = 1.0f;
    lie_deepseek41_q8k_block activation;
    assert(lie_deepseek41_q8k_quantize_reference(
        input, 256u, 256u, &activation, 1u, NULL) == LIE_OK);
    uint8_t weights[84] = {0};
    weights[0] = 1u; /* Group 0: dscale 1, min 0. */
    weights[16] = 1u; /* q2 lane 0 = 1. */
    store_u16_le(weights + 80u, UINT16_C(0x3c00));
    float output = 77.0f;
    assert(lie_deepseek41_q2k_q8k_dot_reference(
        weights, sizeof(weights), &activation, 1u, 256u, &output, NULL) == LIE_OK);
    assert(fabsf(output - 1.0f) < 1.0e-6f);

    /* Isolate the Q2_K affine minimum correction using bsums[0]. */
    memset(weights, 0, sizeof(weights));
    weights[0] = 0x10u; /* scale 0, minimum 1 */
    store_u16_le(weights + 82u, UINT16_C(0x3c00));
    assert(lie_deepseek41_q2k_q8k_dot_reference(
        weights, sizeof(weights), &activation, 1u, 256u, &output, NULL) == LIE_OK);
    assert(fabsf(output + 1.0f) < 1.0e-6f);

    const float original = output;
    store_u16_le(weights + 82u, UINT16_C(0x7e00));
    assert(lie_deepseek41_q2k_q8k_dot_reference(
        weights, sizeof(weights), &activation, 1u, 256u, &output, NULL) == LIE_INVALID);
    assert(output == original);
    assert(lie_deepseek41_q2k_q8k_dot_reference(
        weights, sizeof(weights) - 1u, &activation, 1u, 256u, &output, NULL) == LIE_INVALID);
    assert(output == original);
}

int main(void) {
    test_q8_quantizer();
    test_iq2xxs_q8k_dot();
    test_q2k_q8k_dot();
    puts("DeepSeek V4.1 Q8_K and quantized-dot oracle: ok; CPU reference only.");
    return 0;
}
