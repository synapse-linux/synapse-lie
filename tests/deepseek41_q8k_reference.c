/* SPDX-License-Identifier: MIT */
/* Test-only C17 scalar Q8_K activation and quantized-dot references. The packed
 * IQ2_XXS grid data is attributed in deepseek41_iq2xxs_grid.inc. */
#include "deepseek41_q8k_reference.h"
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define Q2K_BLOCK_BYTES 84u
#define IQ2XXS_BLOCK_BYTES 66u
#define QK_BLOCK_VALUES LIE_DEEPSEEK41_Q8K_BLOCK_VALUES

_Static_assert(sizeof(lie_deepseek41_q8k_block) == 292u,
               "Q8_K activation block layout must be 292 bytes");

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

static int block_scale(const float *values, float *scale, float *maximum) {
    float max_abs = 0.0f;
    float signed_max = 0.0f;
    for (uint32_t i = 0; i < QK_BLOCK_VALUES; ++i) {
        if (!isfinite(values[i])) return 0;
        const float magnitude = fabsf(values[i]);
        if (magnitude > max_abs) {
            max_abs = magnitude;
            signed_max = values[i];
        }
    }
    if (max_abs == 0.0f) {
        *scale = 0.0f;
        *maximum = 0.0f;
        return 1;
    }
    const float inverse_scale = -127.0f / signed_max;
    const float d = 1.0f / inverse_scale;
    if (!isfinite(inverse_scale) || inverse_scale == 0.0f || !isfinite(d)) return 0;
    *scale = inverse_scale;
    *maximum = d;
    return 1;
}

lie_status lie_deepseek41_q8k_quantize_reference(
    const float *input, size_t input_count, uint32_t width,
    lie_deepseek41_q8k_block *output, size_t output_blocks, lie_error *error) {
    if (error) error->message[0] = 0;
    if (!input || !output || !width || width % QK_BLOCK_VALUES)
        return invalid(error, "Invalid Q8_K reference arguments or width alignment");
    const size_t blocks = (size_t)(width / QK_BLOCK_VALUES);
    size_t input_bytes = 0, output_bytes = 0;
    if (!size_multiply((size_t)width, sizeof(*input), &input_bytes) ||
        !size_multiply(blocks, sizeof(*output), &output_bytes))
        return invalid(error, "Q8_K reference extent overflow");
    if (input_count < width || output_blocks < blocks)
        return invalid(error, "Q8_K reference input or output is too small");
    if (overlaps(input, input_bytes, output, output_bytes))
        return invalid(error, "Q8_K reference input and output overlap");
    for (size_t block = 0; block < blocks; ++block) {
        float scale = 0.0f, d = 0.0f;
        if (!block_scale(input + block * QK_BLOCK_VALUES, &scale, &d))
            return invalid(error, "Q8_K reference input or scale is non-finite");
    }

    for (size_t block = 0; block < blocks; ++block) {
        const float *values = input + block * QK_BLOCK_VALUES;
        float inverse_scale = 0.0f, d = 0.0f;
        (void)block_scale(values, &inverse_scale, &d);
        output[block].d = d;
        if (inverse_scale == 0.0f) {
            memset(output[block].qs, 0, sizeof(output[block].qs));
            memset(output[block].bsums, 0, sizeof(output[block].bsums));
            continue;
        }
        for (uint32_t i = 0; i < QK_BLOCK_VALUES; ++i) {
            long quantized = lrintf(inverse_scale * values[i]);
            if (quantized > 127L) quantized = 127L;
            if (quantized < -128L) quantized = -128L;
            output[block].qs[i] = (int8_t)quantized;
        }
        for (uint32_t group = 0; group < LIE_DEEPSEEK41_Q8K_GROUPS; ++group) {
            int32_t sum = 0;
            for (uint32_t lane = 0; lane < LIE_DEEPSEEK41_Q8K_GROUP_VALUES; ++lane)
                sum += output[block].qs[group * LIE_DEEPSEEK41_Q8K_GROUP_VALUES + lane];
            output[block].bsums[group] = (int16_t)sum;
        }
    }
    return LIE_OK;
}

static lie_status validate_activation(const lie_deepseek41_q8k_block *activation,
                                      size_t activation_blocks, size_t required,
                                      lie_error *error) {
    if (!activation || activation_blocks < required)
        return invalid(error, "Q8_K reference activation blocks are too short");
    for (size_t block = 0; block < required; ++block) {
        if (!isfinite(activation[block].d))
            return invalid(error, "Q8_K reference activation scale is non-finite");
        for (uint32_t group = 0; group < LIE_DEEPSEEK41_Q8K_GROUPS; ++group) {
            int32_t sum = 0;
            for (uint32_t lane = 0; lane < LIE_DEEPSEEK41_Q8K_GROUP_VALUES; ++lane)
                sum += activation[block].qs[group * LIE_DEEPSEEK41_Q8K_GROUP_VALUES + lane];
            if (sum != activation[block].bsums[group])
                return invalid(error, "Q8_K reference activation group sum is inconsistent");
        }
    }
    return LIE_OK;
}

static uint8_t iq2_sign_bitmap(uint32_t index) {
    uint32_t parity = 0;
    for (uint32_t bit = 0; bit < 7u; ++bit) parity ^= (index >> bit) & 1u;
    return (uint8_t)(index | (parity << 7u));
}

lie_status lie_deepseek41_iq2xxs_q8k_dot_reference(
    const uint8_t *weights, size_t weight_bytes,
    const lie_deepseek41_q8k_block *activation, size_t activation_blocks,
    uint32_t width, float *output, lie_error *error) {
    if (error) error->message[0] = 0;
    if (!weights || !activation || !output || !width || width % QK_BLOCK_VALUES)
        return invalid(error, "Invalid IQ2_XXS/Q8_K reference arguments or width alignment");
    const size_t blocks = (size_t)(width / QK_BLOCK_VALUES);
    size_t required_weight_bytes = 0, activation_bytes = 0;
    if (!size_multiply(blocks, IQ2XXS_BLOCK_BYTES, &required_weight_bytes) ||
        !size_multiply(blocks, sizeof(*activation), &activation_bytes))
        return invalid(error, "IQ2_XXS/Q8_K reference extent overflow");
    if (weight_bytes < required_weight_bytes)
        return invalid(error, "IQ2_XXS reference weight buffer is too small");
    lie_status rc = validate_activation(activation, activation_blocks, blocks, error);
    if (rc != LIE_OK) return rc;
    if (overlaps(weights, required_weight_bytes, output, sizeof(*output)) ||
        overlaps(activation, activation_bytes, output, sizeof(*output)))
        return invalid(error, "IQ2_XXS/Q8_K reference output aliases an input");
    for (size_t block = 0; block < blocks; ++block)
        if (!isfinite(half_to_float(load_u16_le(weights + block * IQ2XXS_BLOCK_BYTES))))
            return invalid(error, "IQ2_XXS reference weight scale is non-finite");

    float sum = 0.0f;
    for (size_t block = 0; block < blocks; ++block) {
        const uint8_t *data = weights + block * IQ2XXS_BLOCK_BYTES;
        const uint8_t *quants = data + 2u;
        const float d = half_to_float(load_u16_le(data));
        const float combined_scale = d * activation[block].d;
        int32_t block_sum = 0;
        for (uint32_t group = 0; group < 8u; ++group) {
            const uint8_t *packed = quants + group * 8u;
            const uint32_t scale_index = load_u32_le(packed + 4u) >> 28u;
            const int32_t group_scale = (int32_t)(2u * scale_index + 1u);
            int32_t group_dot = 0;
            const uint32_t signs_and_scale = load_u32_le(packed + 4u);
            for (uint32_t vector = 0; vector < 4u; ++vector) {
                const uint32_t sign_index = (signs_and_scale >> (7u * vector)) & 127u;
                const uint8_t signs = iq2_sign_bitmap(sign_index);
                const uint64_t grid = lie_deepseek41_iq2xxs_grid[packed[vector]];
                for (uint32_t lane = 0; lane < 8u; ++lane) {
                    const int32_t magnitude = (int32_t)((grid >> (8u * lane)) & UINT64_C(0xff));
                    const int32_t signed_weight = signs & (uint8_t)(1u << lane) ? -magnitude : magnitude;
                    const uint32_t index = group * 32u + vector * 8u + lane;
                    group_dot += signed_weight * (int32_t)activation[block].qs[index];
                }
            }
            block_sum += group_dot * group_scale;
        }
        sum += combined_scale * (float)block_sum;
    }
    *output = 0.125f * sum;
    return LIE_OK;
}

lie_status lie_deepseek41_q2k_q8k_dot_reference(
    const uint8_t *weights, size_t weight_bytes,
    const lie_deepseek41_q8k_block *activation, size_t activation_blocks,
    uint32_t width, float *output, lie_error *error) {
    if (error) error->message[0] = 0;
    if (!weights || !activation || !output || !width || width % QK_BLOCK_VALUES)
        return invalid(error, "Invalid Q2_K/Q8_K reference arguments or width alignment");
    const size_t blocks = (size_t)(width / QK_BLOCK_VALUES);
    size_t required_weight_bytes = 0, activation_bytes = 0;
    if (!size_multiply(blocks, Q2K_BLOCK_BYTES, &required_weight_bytes) ||
        !size_multiply(blocks, sizeof(*activation), &activation_bytes))
        return invalid(error, "Q2_K/Q8_K reference extent overflow");
    if (weight_bytes < required_weight_bytes)
        return invalid(error, "Q2_K reference weight buffer is too small");
    lie_status rc = validate_activation(activation, activation_blocks, blocks, error);
    if (rc != LIE_OK) return rc;
    if (overlaps(weights, required_weight_bytes, output, sizeof(*output)) ||
        overlaps(activation, activation_bytes, output, sizeof(*output)))
        return invalid(error, "Q2_K/Q8_K reference output aliases an input");
    for (size_t block = 0; block < blocks; ++block) {
        const uint8_t *data = weights + block * Q2K_BLOCK_BYTES;
        if (!isfinite(half_to_float(load_u16_le(data + 80u))) ||
            !isfinite(half_to_float(load_u16_le(data + 82u))))
            return invalid(error, "Q2_K reference weight scale is non-finite");
    }

    float sum = 0.0f;
    for (size_t block = 0; block < blocks; ++block) {
        const uint8_t *data = weights + block * Q2K_BLOCK_BYTES;
        const uint8_t *scales = data;
        const uint8_t *quants = data + 16u;
        int32_t min_sum = 0;
        int32_t quant_sum = 0;
        for (uint32_t group = 0; group < 16u; ++group) {
            const uint32_t scale_min = scales[group];
            const int32_t scale = (int32_t)(scale_min & 15u);
            const int32_t minimum = (int32_t)(scale_min >> 4u);
            min_sum += (int32_t)activation[block].bsums[group] * minimum;
            const uint32_t q_base = 32u * (group / 8u) + 16u * (group & 1u);
            const uint32_t shift = ((group / 2u) & 3u) * 2u;
            int32_t group_dot = 0;
            for (uint32_t lane = 0; lane < 16u; ++lane) {
                const uint32_t q = ((uint32_t)quants[q_base + lane] >> shift) & 3u;
                const uint32_t index = group * 16u + lane;
                group_dot += (int32_t)q * (int32_t)activation[block].qs[index];
            }
            quant_sum += scale * group_dot;
        }
        const float dall = activation[block].d * half_to_float(load_u16_le(data + 80u));
        const float dmin = activation[block].d * half_to_float(load_u16_le(data + 82u));
        sum += dall * (float)quant_sum - dmin * (float)min_sum;
    }
    *output = sum;
    return LIE_OK;
}
