/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_WAVE_PARTITION_PROBE_H
#define LIE_QUALIFICATION_SSM_WAVE_PARTITION_PROBE_H
#include "ssm-probe-binding.h"

#ifdef __cplusplus
extern "C" {
#endif
/* Private same-tile, eight-wave qualification. Shape, borrowed buffers and
 * native convolution boundary are unchanged. No normal model caller. */
bool lie_qualify_ssm_wave_partition(const void *weights, const void *half_input,
    const float *conv_weights, const float *history, float *qkv, float *convolved,
    uint32_t rows, uint32_t m, uint32_t k, uint32_t channels, uint32_t taps,
    void *stream);
#ifdef __cplusplus
}
#endif
#endif
