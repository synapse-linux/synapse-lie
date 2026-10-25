/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_COMPACT_Q8_PROBE_H
#define LIE_QUALIFICATION_SSM_COMPACT_Q8_PROBE_H
#include "ssm-probe-binding.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Private numerical qualification; the native C17 plan and borrowed buffers
 * are unchanged. Not registered in a model or production dispatch. */
bool lie_qualify_ssm_compact_q8(const void *weights,const void *half_input,
    const float *conv_weights,const float *history,float *qkv,float *convolved,
    uint32_t rows,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,
    void *stream);
#ifdef __cplusplus
}
#endif
#endif
