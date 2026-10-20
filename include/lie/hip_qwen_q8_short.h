/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_Q8_SHORT_H
#define LIE_HIP_QWEN_Q8_SHORT_H
#include "lie/qwen_q8_short.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed nonoverlapping device spans, same stream as the caller. Weights
 * are original Q8_0 (34 bytes/block32); input is existing padded Q8_1 (36
 * bytes/block32), not BF16 nor a new requantization. Output rows*m F32.
 * No allocation, sync, conversion or HIP last-error query. False refuses a
 * binding before enqueue; caller retains its usual enqueue/completion checks. */
bool lie_hip_qwen_q8_short(const void *weights,const void *input,float *output,
    size_t m,size_t rows,size_t k,uint32_t output_waves,void *stream);
#ifdef __cplusplus
}
#endif
#endif
