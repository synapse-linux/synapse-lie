/* SPDX-License-Identifier: MIT */
/* Test-only scalar decode of the GGUF Q2_K block contract. The 84-byte layout
 * and bit ordering are independently implemented from the pinned MIT DS4
 * source reference in third_party/ds4-spark-top5/reference/ds4.c. */
#include "deepseek41_q2k_reference.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define Q2K_BLOCK_VALUES 256u
#define Q2K_BLOCK_BYTES 84u

static lie_status invalid(lie_error *error, const char *message) {
    if (error) snprintf(error->message, sizeof(error->message), "%s", message);
    return LIE_INVALID;
}

static float half_to_float(uint16_t bits) {
    const uint32_t sign = (uint32_t)(bits >> 15u);
    const uint32_t exponent = ((uint32_t)bits >> 10u) & 31u;
    const uint32_t fraction = (uint32_t)bits & 1023u;
    float value;
    if (exponent == 31u) return fraction ? NAN : INFINITY;
    if (exponent == 0u) {
        value = ldexpf((float)fraction, -24);
    } else {
        value = ldexpf((float)(1024u + fraction), (int)exponent - 25);
    }
    return sign ? -value : value;
}

static uint16_t load_u16_le(const uint8_t *bytes) {
    return (uint16_t)((uint16_t)bytes[0] | ((uint16_t)bytes[1] << 8u));
}

static int size_multiply(size_t a, size_t b, size_t *result) {
    if (a && b > SIZE_MAX / a) return 0;
    *result = a * b;
    return 1;
}

static int overlaps(const void *a, size_t a_bytes, const void *b, size_t b_bytes) {
    const uintptr_t ap = (uintptr_t)a, bp = (uintptr_t)b;
    if (a_bytes > UINTPTR_MAX - ap || b_bytes > UINTPTR_MAX - bp) return 1;
    return ap < bp + b_bytes && bp < ap + a_bytes;
}

lie_status lie_deepseek41_q2k_dequantize_reference(
    const uint8_t *encoded, size_t encoded_bytes, uint32_t width,
    float *output, size_t output_count, lie_error *error) {
    if (error) error->message[0] = 0;
    if (!encoded || !output || !width || width % Q2K_BLOCK_VALUES)
        return invalid(error, "Invalid Q2_K reference arguments or width alignment");

    const size_t blocks = (size_t)(width / Q2K_BLOCK_VALUES);
    size_t output_bytes = 0;
    if (blocks > SIZE_MAX / Q2K_BLOCK_BYTES ||
        !size_multiply((size_t)width, sizeof(*output), &output_bytes))
        return invalid(error, "Q2_K reference extent overflow");
    const size_t required_bytes = blocks * Q2K_BLOCK_BYTES;
    if (encoded_bytes < required_bytes || output_count < width)
        return invalid(error, "Q2_K reference buffer is too small");
    if (overlaps(encoded, required_bytes, output, output_bytes))
        return invalid(error, "Q2_K reference input and output overlap");

    /* Validate every scale before writing any output, preserving no-mutation
     * semantics even when a later block contains a non-finite half value. */
    for (size_t block = 0; block < blocks; ++block) {
        const uint8_t *data = encoded + block * Q2K_BLOCK_BYTES;
        const float d = half_to_float(load_u16_le(data + 80u));
        const float dmin = half_to_float(load_u16_le(data + 82u));
        if (!isfinite(d) || !isfinite(dmin))
            return invalid(error, "Q2_K reference scale is non-finite");
    }

    for (size_t block = 0; block < blocks; ++block) {
        const uint8_t *data = encoded + block * Q2K_BLOCK_BYTES;
        const uint8_t *scales = data;
        const uint8_t *quants = data + 16u;
        const float d = half_to_float(load_u16_le(data + 80u));
        const float dmin = half_to_float(load_u16_le(data + 82u));
        for (uint32_t lane = 0; lane < Q2K_BLOCK_VALUES; ++lane) {
            const uint32_t group = lane / 16u;
            const uint32_t in_group = lane - group * 16u;
            const uint32_t group_pair = group & 1u;
            const uint32_t q_base = 32u * (group / 8u) + 16u * group_pair;
            const uint32_t shift = ((group / 2u) & 3u) * 2u;
            const uint32_t q = ((uint32_t)quants[q_base + in_group] >> shift) & 3u;
            const uint32_t scale_min = scales[group];
            const float scale = (float)(scale_min & 15u);
            const float minimum = (float)(scale_min >> 4u);
            output[block * Q2K_BLOCK_VALUES + lane] =
                d * scale * (float)q - dmin * minimum;
        }
    }
    return LIE_OK;
}
