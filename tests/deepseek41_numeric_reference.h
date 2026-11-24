/* SPDX-License-Identifier: MIT */
#ifndef DEEPSEEK41_NUMERIC_REFERENCE_H
#define DEEPSEEK41_NUMERIC_REFERENCE_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    LIE_DEEPSEEK41_BF16 = 0,
    LIE_DEEPSEEK41_FP8_E8M0 = 1,
    LIE_DEEPSEEK41_FP4_E8M0 = 2,
    LIE_DEEPSEEK41_FP4_E4M3 = 3
} lie_deepseek41_activation_format;

/* CPU scalar/block oracle for DS4's V4.1 activation rounding contract. This is
 * test/reference arithmetic, not model forward, a provider or a device kernel.
 * Input is row-major F32 and is rounded in place only on successful validation. */
lie_status lie_deepseek41_activation_reference(
    float *values, size_t value_count, uint32_t width, uint32_t rows,
    lie_deepseek41_activation_format format, lie_error *error);
#ifdef __cplusplus
}
#endif
#endif
