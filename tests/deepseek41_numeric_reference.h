/* SPDX-License-Identifier: MIT */
#ifndef DEEPSEEK41_NUMERIC_REFERENCE_H
#define DEEPSEEK41_NUMERIC_REFERENCE_H
#include "lie/executor.h"
#include "lie/deepseek41_activation.h"
#ifdef __cplusplus
extern "C" {
#endif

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
