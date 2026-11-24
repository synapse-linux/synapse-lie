/* SPDX-License-Identifier: MIT */
#include "deepseek41_iq2xxs_reference.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define BLOCK_VALUES 256u
#define BLOCK_BYTES 66u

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

static uint8_t sign_bits(uint32_t index) {
    uint32_t parity = 0;
    for (uint32_t bit = 0; bit < 7u; ++bit) parity ^= (index >> bit) & 1u;
    return (uint8_t)(index | (parity << 7u));
}

static void fill_sign_coverage_block(uint8_t *block, uint16_t d_bits,
                                     uint32_t block_index) {
    memset(block, 0, BLOCK_BYTES);
    store_u16_le(block, d_bits);
    uint8_t *quants = block + 2u;
    for (uint32_t group = 0; group < 8u; ++group) {
        uint8_t *packed = quants + group * 8u;
        const uint32_t scale = (block_index * 8u + group) % 16u;
        uint32_t scale_signs = scale << 28u;
        for (uint32_t vector = 0; vector < 4u; ++vector) {
            const uint32_t sign_index = block_index * 32u + group * 4u + vector;
            packed[vector] = 0u; /* Grid 0 is eight magnitudes of 8. */
            scale_signs |= sign_index << (7u * vector);
        }
        store_u32_le(packed + 4u, scale_signs);
    }
}

static void test_all_signs_scales_and_block_scales(void) {
    uint8_t encoded[4u * BLOCK_BYTES];
    float output[4u * BLOCK_VALUES];
    const uint16_t d_bits[4] = {
        UINT16_C(0x3c00), UINT16_C(0x3800),
        UINT16_C(0x4000), UINT16_C(0x3400)
    };
    const float d_values[4] = {1.0f, 0.5f, 2.0f, 0.25f};
    for (uint32_t block = 0; block < 4u; ++block)
        fill_sign_coverage_block(encoded + block * BLOCK_BYTES, d_bits[block], block);

    assert(lie_deepseek41_iq2xxs_dequantize_reference(
        encoded, sizeof(encoded), 4u * BLOCK_VALUES, output,
        4u * BLOCK_VALUES, NULL) == LIE_OK);
    for (uint32_t block = 0; block < 4u; ++block) {
        for (uint32_t group = 0; group < 8u; ++group) {
            const uint32_t scale_index = (block * 8u + group) % 16u;
            const float magnitude = d_values[block] * (float)(2u * scale_index + 1u);
            for (uint32_t vector = 0; vector < 4u; ++vector) {
                const uint32_t sign_index = block * 32u + group * 4u + vector;
                const uint8_t signs = sign_bits(sign_index);
                for (uint32_t lane = 0; lane < 8u; ++lane) {
                    const uint32_t index = block * BLOCK_VALUES + group * 32u + vector * 8u + lane;
                    const float expected = signs & (uint8_t)(1u << lane) ? -magnitude : magnitude;
                    assert(output[index] == expected);
                }
            }
        }
    }
}

static void test_grid_indices_and_lane_order(void) {
    uint8_t encoded[BLOCK_BYTES] = {0};
    float output[BLOCK_VALUES] = {0};
    store_u16_le(encoded, UINT16_C(0x3c00)); /* d = 1 */
    uint8_t *quants = encoded + 2u;

    /* Grid IDs 0..3 and sign IDs 0..3 in the first 32-value group. */
    quants[0] = 0u;
    quants[1] = 1u;
    quants[2] = 2u;
    quants[3] = 3u;
    const uint32_t signs = (1u << 7u) | (2u << 14u) | (3u << 21u);
    store_u32_le(quants + 4u, signs);

    /* Exercise the last grid entry in the next group, all-positive signs. */
    quants[8u + 3u] = 255u;

    assert(lie_deepseek41_iq2xxs_dequantize_reference(
        encoded, sizeof(encoded), BLOCK_VALUES, output, BLOCK_VALUES, NULL) == LIE_OK);
    for (uint32_t lane = 0; lane < 8u; ++lane) assert(output[lane] == 1.0f);
    assert(output[8] == -5.375f && output[15] == -1.0f);
    for (uint32_t lane = 1; lane < 7u; ++lane) assert(output[8u + lane] == 1.0f);
    assert(output[16] == 3.125f && output[17] == -3.125f && output[23] == -1.0f);
    for (uint32_t lane = 2; lane < 7u; ++lane) assert(output[16u + lane] == 1.0f);
    assert(output[24] == -1.0f && output[25] == -5.375f && output[31] == 1.0f);
    for (uint32_t lane = 2; lane < 8u; ++lane) assert(output[24u + lane] == 1.0f);
    const float last_grid[8] = {1.0f, 3.125f, 1.0f, 1.0f, 3.125f, 5.375f, 5.375f, 5.375f};
    for (uint32_t lane = 0; lane < 8u; ++lane) assert(output[56u + lane] == last_grid[lane]);
}

static void test_refusal_preserves_output(void) {
    uint8_t encoded[2u * BLOCK_BYTES] = {0};
    float output[2u * BLOCK_VALUES];
    float original[2u * BLOCK_VALUES];
    for (size_t i = 0; i < 2u * BLOCK_VALUES; ++i) output[i] = (float)i + 0.25f;
    memcpy(original, output, sizeof(output));

    assert(lie_deepseek41_iq2xxs_dequantize_reference(
        encoded, sizeof(encoded), 255u, output, 2u * BLOCK_VALUES, NULL) == LIE_INVALID);
    assert(memcmp(output, original, sizeof(output)) == 0);
    assert(lie_deepseek41_iq2xxs_dequantize_reference(
        encoded, sizeof(encoded) - 1u, 2u * BLOCK_VALUES, output,
        2u * BLOCK_VALUES, NULL) == LIE_INVALID);
    assert(memcmp(output, original, sizeof(output)) == 0);
    assert(lie_deepseek41_iq2xxs_dequantize_reference(
        encoded, sizeof(encoded), 2u * BLOCK_VALUES, output,
        2u * BLOCK_VALUES - 1u, NULL) == LIE_INVALID);
    assert(memcmp(output, original, sizeof(output)) == 0);

    store_u16_le(encoded + BLOCK_BYTES, UINT16_C(0x7e00));
    assert(lie_deepseek41_iq2xxs_dequantize_reference(
        encoded, sizeof(encoded), 2u * BLOCK_VALUES, output,
        2u * BLOCK_VALUES, NULL) == LIE_INVALID);
    assert(memcmp(output, original, sizeof(output)) == 0);

    union { max_align_t alignment; uint8_t bytes[BLOCK_BYTES]; } aliased = {0};
    assert(lie_deepseek41_iq2xxs_dequantize_reference(
        aliased.bytes, sizeof(aliased.bytes), BLOCK_VALUES,
        (float *)(void *)aliased.bytes, BLOCK_VALUES, NULL) == LIE_INVALID);
}

int main(void) {
    test_all_signs_scales_and_block_scales();
    test_grid_indices_and_lane_order();
    test_refusal_preserves_output();
    puts("DeepSeek V4.1 IQ2_XXS decode oracle: ok; CPU reference only.");
    return 0;
}
