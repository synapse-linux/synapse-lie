/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUAL_SSM_FP64_ORACLE_H
#define LIE_QUAL_SSM_FP64_ORACLE_H
#include <stdbool.h>
#include <stdint.h>
/* Qualification only. Four input rows; output is four column-major columns
 * of length m. CPU callers may decode/convert representations, not perform
 * original-weight matrix, convolution, or activation arithmetic. */
bool lie_qual_ssm_fp64(const double *weights, const double *input,
    const double *coefficients, uint32_t m, uint32_t k, uint32_t channels,
    double *raw, double *preactivation, float *activated);
bool lie_qual_ssm_fp64_fixture(void);
#endif
