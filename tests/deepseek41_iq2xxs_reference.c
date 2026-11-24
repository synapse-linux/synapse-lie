/* SPDX-License-Identifier: MIT */
/* Test-only scalar IQ2_XXS decode from GGUF block bytes. The 256-entry grid
 * data is separately attributed in deepseek41_iq2xxs_grid.inc; the bit-field,
 * scale and sign expansion below is an independent scalar implementation of
 * the format documented by the pinned MIT DS4 reference. */
#include "deepseek41_iq2xxs_reference.h"
#include <math.h>
#include <stdint.h>
#include <stdio.h>

#define IQ2XXS_BLOCK_VALUES 256u
#define IQ2XXS_BLOCK_BYTES 66u

#include "deepseek41_iq2xxs_grid.inc"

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

static uint32_t load_u32_le(const uint8_t *bytes) {
    return (uint32_t)bytes[0] | ((uint32_t)bytes[1] << 8u) |
           ((uint32_t)bytes[2] << 16u) | ((uint32_t)bytes[3] << 24u);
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

/* GGML's seven-bit sign index denotes an even-parity eight-bit sign vector. */
static uint8_t sign_bitmap(uint32_t index) {
    uint32_t parity = 0;
    for (uint32_t bit = 0; bit < 7u; ++bit)
        parity ^= (index >> bit) & 1u;
    return (uint8_t)(index | (parity << 7u));
}

lie_status lie_deepseek41_iq2xxs_dequantize_reference(
    const uint8_t *encoded, size_t encoded_bytes, uint32_t width,
    float *output, size_t output_count, lie_error *error) {
    if (error) error->message[0] = 0;
    if (!encoded || !output || !width || width % IQ2XXS_BLOCK_VALUES)
        return invalid(error, "Invalid IQ2_XXS reference arguments or width alignment");

    const size_t blocks = (size_t)(width / IQ2XXS_BLOCK_VALUES);
    size_t output_bytes = 0;
    if (blocks > SIZE_MAX / IQ2XXS_BLOCK_BYTES ||
        !size_multiply((size_t)width, sizeof(*output), &output_bytes))
        return invalid(error, "IQ2_XXS reference extent overflow");
    const size_t required_bytes = blocks * IQ2XXS_BLOCK_BYTES;
    if (encoded_bytes < required_bytes || output_count < width)
        return invalid(error, "IQ2_XXS reference buffer is too small");
    if (overlaps(encoded, required_bytes, output, output_bytes))
        return invalid(error, "IQ2_XXS reference input and output overlap");

    for (size_t block = 0; block < blocks; ++block) {
        const uint8_t *data = encoded + block * IQ2XXS_BLOCK_BYTES;
        if (!isfinite(half_to_float(load_u16_le(data))))
            return invalid(error, "IQ2_XXS reference scale is non-finite");
    }

    for (size_t block = 0; block < blocks; ++block) {
        const uint8_t *data = encoded + block * IQ2XXS_BLOCK_BYTES;
        const uint8_t *quants = data + 2u;
        const float d = half_to_float(load_u16_le(data));
        for (uint32_t group = 0; group < IQ2XXS_BLOCK_VALUES / 32u; ++group) {
            const uint8_t *packed = quants + group * 8u;
            const uint32_t scales_and_signs = load_u32_le(packed + 4u);
            const uint32_t scale_index = scales_and_signs >> 28u;
            const float scale = d * (0.5f + (float)scale_index) * 0.25f;
            for (uint32_t vector = 0; vector < 4u; ++vector) {
                const uint32_t grid_index = packed[vector];
                const uint32_t sign_index = (scales_and_signs >> (7u * vector)) & 127u;
                const uint8_t signs = sign_bitmap(sign_index);
                const uint64_t grid = lie_deepseek41_iq2xxs_grid[grid_index];
                for (uint32_t lane = 0; lane < 8u; ++lane) {
                    const uint32_t destination = group * 32u + vector * 8u + lane;
                    const float sign = (signs & (uint8_t)(1u << lane)) ? -1.0f : 1.0f;
                    const float magnitude = (float)((grid >> (8u * lane)) & UINT64_C(0xff));
                    output[block * IQ2XXS_BLOCK_VALUES + destination] =
                        scale * magnitude * sign;
                }
            }
        }
    }
    return LIE_OK;
}
