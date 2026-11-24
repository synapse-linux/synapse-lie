/* SPDX-License-Identifier: MIT */
#include "deepseek41_q2k_reference.h"
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define BLOCK_VALUES 256u
#define BLOCK_BYTES 84u

static void store_u16_le(uint8_t *p, uint16_t value) {
    p[0] = (uint8_t)value;
    p[1] = (uint8_t)(value >> 8u);
}

static uint32_t q2_expected(uint32_t group, uint8_t packed) {
    const uint32_t shift = ((group / 2u) & 3u) * 2u;
    return ((uint32_t)packed >> shift) & 3u;
}

static void test_two_block_q2k_layout_and_scales(void) {
    uint8_t encoded[2u * BLOCK_BYTES];
    float output[2u * BLOCK_VALUES];
    memset(encoded, 0, sizeof(encoded));
    memset(output, 0, sizeof(output));

    uint8_t *first = encoded;
    for (uint32_t group = 0; group < 16u; ++group) {
        const uint8_t scale = (uint8_t)((group % 15u) + 1u);
        const uint8_t minimum = (uint8_t)group;
        first[group] = (uint8_t)((minimum << 4u) | scale);
    }
    memset(first + 16u, 0xe4, 32u);
    memset(first + 48u, 0x39, 32u);
    store_u16_le(first + 80u, UINT16_C(0x3800)); /* d = 0.5 */
    store_u16_le(first + 82u, UINT16_C(0x3400)); /* dmin = 0.25 */

    uint8_t *second = encoded + BLOCK_BYTES;
    for (uint32_t group = 0; group < 16u; ++group) second[group] = 0x02u;
    memset(second + 16u, 0x39, 32u);
    memset(second + 48u, 0xe4, 32u);
    store_u16_le(second + 80u, UINT16_C(0x3c00)); /* d = 1 */
    store_u16_le(second + 82u, UINT16_C(0x0000)); /* dmin = 0 */

    assert(lie_deepseek41_q2k_dequantize_reference(
        encoded, sizeof(encoded), 2u * BLOCK_VALUES, output,
        2u * BLOCK_VALUES, NULL) == LIE_OK);
    for (uint32_t lane = 0; lane < BLOCK_VALUES; ++lane) {
        const uint32_t group = lane / 16u;
        const uint8_t packed = group < 8u ? 0xe4u : 0x39u;
        const float q = (float)q2_expected(group, packed);
        const float scale = (float)((group % 15u) + 1u);
        const float minimum = (float)group;
        const float expected = 0.5f * scale * q - 0.25f * minimum;
        assert(output[lane] == expected);
        const uint8_t second_packed = group < 8u ? 0x39u : 0xe4u;
        const float second_q = (float)q2_expected(group, second_packed);
        assert(output[BLOCK_VALUES + lane] == 2.0f * second_q);
    }
}

static void test_refusal_preserves_output(void) {
    uint8_t encoded[2u * BLOCK_BYTES] = {0};
    float output[2u * BLOCK_VALUES];
    float original[2u * BLOCK_VALUES];
    for (size_t i = 0; i < 2u * BLOCK_VALUES; ++i) output[i] = (float)i + 0.25f;
    memcpy(original, output, sizeof(output));

    assert(lie_deepseek41_q2k_dequantize_reference(
        encoded, sizeof(encoded), 255u, output, 2u * BLOCK_VALUES, NULL) == LIE_INVALID);
    assert(memcmp(output, original, sizeof(output)) == 0);
    assert(lie_deepseek41_q2k_dequantize_reference(
        encoded, sizeof(encoded) - 1u, 2u * BLOCK_VALUES, output,
        2u * BLOCK_VALUES, NULL) == LIE_INVALID);
    assert(memcmp(output, original, sizeof(output)) == 0);
    assert(lie_deepseek41_q2k_dequantize_reference(
        encoded, sizeof(encoded), 2u * BLOCK_VALUES, output,
        2u * BLOCK_VALUES - 1u, NULL) == LIE_INVALID);
    assert(memcmp(output, original, sizeof(output)) == 0);

    store_u16_le(encoded + BLOCK_BYTES + 80u, UINT16_C(0x7e00));
    assert(lie_deepseek41_q2k_dequantize_reference(
        encoded, sizeof(encoded), 2u * BLOCK_VALUES, output,
        2u * BLOCK_VALUES, NULL) == LIE_INVALID);
    assert(memcmp(output, original, sizeof(output)) == 0);

    union { max_align_t alignment; uint8_t bytes[BLOCK_BYTES]; } aliased = {0};
    assert(lie_deepseek41_q2k_dequantize_reference(
        aliased.bytes, sizeof(aliased.bytes), BLOCK_VALUES,
        (float *)(void *)aliased.bytes, BLOCK_VALUES, NULL) == LIE_INVALID);
}

int main(void) {
    test_two_block_q2k_layout_and_scales();
    test_refusal_preserves_output();
    puts("DeepSeek V4.1 Q2_K decode oracle: ok; CPU reference only.");
    return 0;
}
