/* SPDX-License-Identifier: MIT */
#ifndef LIE_SSM_EPILOGUE_VECTOR_PROBE_H
#define LIE_SSM_EPILOGUE_VECTOR_PROBE_H
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_ssm_epilogue_vector(const void *weights, const void *input,
    const float *coefficients, const float *history, float *qkv, float *convolved,
    uint32_t rows, uint32_t features, uint32_t columns, uint32_t channels,
    uint32_t taps, void *stream);
#ifdef __cplusplus
}
#endif
#endif
