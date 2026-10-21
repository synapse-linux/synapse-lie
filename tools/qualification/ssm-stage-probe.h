/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_STAGE_PROBE_H
#define LIE_QUALIFICATION_SSM_STAGE_PROBE_H
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Private synthetic diagnostic. Borrowed spans, no allocation or host drain.
 * Three wall-clock samples per wave; sample 2 precedes global-store retirement.
 * This interface is not part of the model, engine or public LIE ABI. */
bool lie_qualify_ssm_stages(const void *weights,const void *half_input,
    const float *conv_weights,const float *history,float *qkv,float *convolved,
    uint32_t rows,uint32_t m,uint32_t k,uint32_t channels,uint32_t taps,
    void *stream,uint64_t *stamps,size_t stamp_words);
#ifdef __cplusplus
}
#endif
#endif
