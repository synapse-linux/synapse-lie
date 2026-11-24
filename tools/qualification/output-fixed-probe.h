/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_OUTPUT_FIXED_PROBE_H
#define LIE_QUALIFY_OUTPUT_FIXED_PROBE_H
#include "lie/qwen_output_q8_address.h"
#ifdef __cplusplus
extern "C" {
#endif
/* 0: actual native;1: shape constants with guards;2: proven complete tile.
 * Only the native entry accepts the inherited non2048 numerical envelope. */
bool lie_qualify_output_fixed(const void *weights,const void *input,float *output,
    uint32_t rows,uint32_t m,uint32_t k,unsigned variant,void *stream);
const void *lie_qualify_output_fixed_kernel(unsigned variant);
#ifdef __cplusplus
}
#endif
#endif
