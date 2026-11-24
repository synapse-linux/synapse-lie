/* SPDX-License-Identifier: MIT */
/* Four-channel split from antirez/ds4 b3f50180, rocm/ds4_rocm_hc.cuh.
 * Copyright (c) 2026 The ds4.c authors. See third_party/ds4-spark-top5/LICENSE. */
#ifndef LIE_DEEPSEEK41_HC_MATH_H
#define LIE_DEEPSEEK41_HC_MATH_H
#include "lie/deepseek41_layout.h"
#include <math.h>
#include <stdint.h>

#if defined(__HIP__)
#define LIE_DEEPSEEK41_HC_HD __host__ __device__
#else
#define LIE_DEEPSEEK41_HC_HD
#endif

LIE_DEEPSEEK41_HC_HD static inline void lie_deepseek41_hc_split_values(
    float *split, const float *mix, const float *scale, const float *bias) {
    const uint32_t n = LIE_DEEPSEEK41_HC_CHANNELS;
    const float eps = LIE_DEEPSEEK41_HC_EPSILON;
    for (uint32_t i = 0; i < n; ++i) {
        const float z = mix[i] * scale[0] + bias[i];
        split[i] = 1.0f / (1.0f + expf(-z)) + eps;
    }
    for (uint32_t i = n; i < 2u * n; ++i) {
        const float z = mix[i] * scale[1] + bias[i];
        split[i] = 2.0f / (1.0f + expf(-z));
    }
    float matrix[LIE_DEEPSEEK41_HC_CHANNELS * LIE_DEEPSEEK41_HC_CHANNELS];
    for (uint32_t row = 0; row < n; ++row) {
        float peak = -INFINITY;
        for (uint32_t col = 0; col < n; ++col) {
            const uint32_t i = row * n + col;
            const float value = mix[2u * n + i] * scale[2] + bias[2u * n + i];
            matrix[i] = value;
            peak = fmaxf(peak, value);
        }
        float sum = 0.0f;
        for (uint32_t col = 0; col < n; ++col) {
            const uint32_t i = row * n + col;
            matrix[i] = expf(matrix[i] - peak);
            sum += matrix[i];
        }
        for (uint32_t col = 0; col < n; ++col)
            matrix[row * n + col] = matrix[row * n + col] / sum + eps;
    }
    for (uint32_t step = 0; step < LIE_DEEPSEEK41_HC_SINKHORN_ITERATIONS; ++step) {
        if (step) {
            for (uint32_t row = 0; row < n; ++row) {
                float sum = eps;
                for (uint32_t col = 0; col < n; ++col)
                    sum += matrix[row * n + col];
                for (uint32_t col = 0; col < n; ++col)
                    matrix[row * n + col] /= sum;
            }
        }
        for (uint32_t col = 0; col < n; ++col) {
            float sum = eps;
            for (uint32_t row = 0; row < n; ++row)
                sum += matrix[row * n + col];
            for (uint32_t row = 0; row < n; ++row)
                matrix[row * n + col] /= sum;
        }
    }
    for (uint32_t i = 0; i < n * n; ++i)
        split[2u * n + i] = matrix[i];
}

#undef LIE_DEEPSEEK41_HC_HD
#endif
