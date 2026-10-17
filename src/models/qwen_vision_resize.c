/* SPDX-License-Identifier: MIT */
/* Exact uint8 bicubic image preparation port from the pinned MIT Qwen source. */
#include "lie/qwen_vision_resize.h"
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { k_resize_factor = 32, k_min_pixels = 65536,
       k_max_pixels = 16777216, k_max_input_pixels = 32 * 1024 * 1024 };

typedef struct {
    uint32_t begin;
    size_t count;
    double *coefficients;
    int16_t *weights;
} resize_filter;

typedef struct {
    resize_filter *rows;
    size_t count;
    unsigned precision;
} resize_bank;

static lie_status fail(lie_error *error, lie_status status, const char *message) {
    if (error) snprintf(error->message, sizeof(error->message), "%s", message);
    return status;
}

static uint32_t round_even(double value) {
    double whole = floor(value);
    double part = value - whole;
    return (uint32_t)(whole + (part > 0.5 ||
        (part == 0.5 && ((uint32_t)whole & 1u))));
}

static double cubic(double value) {
    value = fabs(value);
    if (value < 1.0) return ((1.5 * value - 2.5) * value) * value + 1.0;
    if (value < 2.0) return (((-0.5 * value + 2.5) * value - 4.0) * value) + 2.0;
    return 0.0;
}

static void close_bank(resize_bank *bank) {
    if (!bank) return;
    for (size_t i = 0; i < bank->count; ++i) {
        free(bank->rows[i].coefficients);
        free(bank->rows[i].weights);
    }
    free(bank->rows);
    *bank = (resize_bank){0};
}

static bool open_bank(uint32_t input, uint32_t output, resize_bank *bank) {
    const double scale = (double)input / output;
    const double antialias = scale > 1.0 ? scale : 1.0;
    const double support = antialias * 2.0;
    double maximum = 0.0;
    bank->rows = calloc(output, sizeof(*bank->rows));
    if (!bank->rows) return false;
    bank->count = output;
    for (uint32_t i = 0; i < output; ++i) {
        const double center = (i + 0.5) * scale;
        const int begin = (int)(center - support + 0.5) > 0 ?
            (int)(center - support + 0.5) : 0;
        const int end = (int)(center + support + 0.5) < (int)input ?
            (int)(center + support + 0.5) : (int)input;
        resize_filter *filter = &bank->rows[i];
        filter->begin = (uint32_t)begin;
        filter->count = (size_t)(end - begin);
        filter->coefficients = malloc(filter->count * sizeof(double));
        filter->weights = malloc(filter->count * sizeof(int16_t));
        if (!filter->coefficients || !filter->weights) return false;
        double sum = 0.0;
        for (int j = begin; j < end; ++j) {
            const double weight = cubic((j + 0.5 - center) / antialias);
            filter->coefficients[j - begin] = weight;
            sum += weight;
        }
        for (size_t j = 0; j < filter->count; ++j) {
            filter->coefficients[j] /= sum;
            if (filter->coefficients[j] > maximum)
                maximum = filter->coefficients[j];
        }
    }
    for (; bank->precision < 22; ++bank->precision) {
        if ((int)(0.5 + maximum * (1u << (bank->precision + 1))) >= (1 << 15))
            break;
    }
    for (size_t i = 0; i < bank->count; ++i) {
        resize_filter *filter = &bank->rows[i];
        for (size_t j = 0; j < filter->count; ++j) {
            const double scaled = filter->coefficients[j] * (1u << bank->precision);
            filter->weights[j] = (int16_t)(scaled < 0.0 ? scaled - 0.5 : scaled + 0.5);
        }
        free(filter->coefficients);
        filter->coefficients = NULL;
    }
    return true;
}

static uint8_t pixel(int64_t value, unsigned precision) {
    value >>= precision;
    if (value < 0) value = 0;
    if (value > 255) value = 255;
    return (uint8_t)value;
}

lie_status lie_qwen_vision_resize_shape(uint32_t input_width,
    uint32_t input_height, size_t input_bytes, uint32_t *output_width,
    uint32_t *output_height, lie_error *error) {
    const uint64_t input_pixels = (uint64_t)input_width * input_height;
    if (!input_width || !input_height || input_pixels > k_max_input_pixels ||
        input_bytes != input_pixels * 3 ||
        (double)(input_width > input_height ? input_width : input_height) /
            (input_width < input_height ? input_width : input_height) > 200.0 ||
        !output_width || !output_height)
        return fail(error, LIE_INVALID, "invalid image dimensions or aspect ratio");
    uint32_t height = round_even((double)input_height / k_resize_factor) * k_resize_factor;
    uint32_t width = round_even((double)input_width / k_resize_factor) * k_resize_factor;
    const uint64_t rounded_pixels = (uint64_t)height * width;
    if (rounded_pixels > k_max_pixels) {
        const double beta = sqrt((double)input_width * input_height / k_max_pixels);
        height = (uint32_t)floor(input_height / beta / k_resize_factor) * k_resize_factor;
        width = (uint32_t)floor(input_width / beta / k_resize_factor) * k_resize_factor;
        if (height < k_resize_factor) height = k_resize_factor;
        if (width < k_resize_factor) width = k_resize_factor;
    } else if (rounded_pixels < k_min_pixels) {
        const double beta = sqrt((double)k_min_pixels /
            ((double)input_width * input_height));
        height = (uint32_t)ceil(input_height * beta / k_resize_factor) * k_resize_factor;
        width = (uint32_t)ceil(input_width * beta / k_resize_factor) * k_resize_factor;
    }
    *output_width = width;
    *output_height = height;
    return LIE_OK;
}

lie_status lie_qwen_vision_resize_pixels(const uint8_t *input,
    uint32_t input_width, uint32_t input_height, uint8_t *output,
    uint32_t output_width, uint32_t output_height, lie_error *error) {
    uint32_t expected_width = 0, expected_height = 0;
    lie_status status = lie_qwen_vision_resize_shape(input_width, input_height,
        (size_t)input_width * input_height * 3, &expected_width, &expected_height, error);
    if (status != LIE_OK) return status;
    if (!input || !output || expected_width != output_width ||
        expected_height != output_height)
        return fail(error, LIE_INVALID, "invalid Qwen resize buffer or shape");
    const size_t output_bytes = (size_t)output_width * output_height * 3;
    if (input_width == output_width && input_height == output_height) {
        memcpy(output, input, output_bytes);
        return LIE_OK;
    }
    resize_bank horizontal = {0}, vertical = {0};
    uint8_t *intermediate = NULL;
    if (!open_bank(input_width, output_width, &horizontal) ||
        !open_bank(input_height, output_height, &vertical) ||
        !(intermediate = malloc((size_t)output_width * input_height * 3))) {
        status = fail(error, LIE_RESOURCE_LIMIT, "Qwen image resize allocation failed");
        goto done;
    }
    for (uint32_t y = 0; y < input_height; ++y) {
        for (uint32_t x = 0; x < output_width; ++x) {
            const resize_filter *filter = &horizontal.rows[x];
            for (size_t c = 0; c < 3; ++c) {
                int64_t value = (int64_t)1 << (horizontal.precision - 1);
                for (size_t j = 0; j < filter->count; ++j)
                    value += input[((size_t)y * input_width + filter->begin + j) * 3 + c] *
                        filter->weights[j];
                intermediate[((size_t)y * output_width + x) * 3 + c] =
                    pixel(value, horizontal.precision);
            }
        }
    }
    for (uint32_t y = 0; y < output_height; ++y) {
        const resize_filter *filter = &vertical.rows[y];
        for (uint32_t x = 0; x < output_width; ++x) {
            for (size_t c = 0; c < 3; ++c) {
                int64_t value = (int64_t)1 << (vertical.precision - 1);
                for (size_t j = 0; j < filter->count; ++j)
                    value += intermediate[((size_t)(filter->begin + j) * output_width + x) * 3 + c] *
                        filter->weights[j];
                output[((size_t)y * output_width + x) * 3 + c] =
                    pixel(value, vertical.precision);
            }
        }
    }
    status = LIE_OK;
done:
    free(intermediate);
    close_bank(&horizontal);
    close_bank(&vertical);
    return status;
}
