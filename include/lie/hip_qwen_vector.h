/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_VECTOR_H
#define LIE_HIP_QWEN_VECTOR_H
#include "lie/qwen_vector.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Borrowed spans/stream. Existing HIP last-error statuses:0 success,-1 invalid,
 * -2 quantize enqueue error,-3 vector enqueue error. No allocation/drain. */
/* Generic quantizer preserves enqueue-only status; its caller owns the exact
 * original HIP last-error query. */
bool lie_hip_qwen_quantize_q8_1_enqueue(const float *,void *,const lie_qwen_q8_1_view *,void *);
int lie_hip_qwen_quantize_q8_1(const float *,void *,size_t rows,size_t k,void *);
int lie_hip_qwen_q8_vector(const void *weights,const void *gate,const void *input,
    float *output,size_t m,size_t rows,size_t k,void *stream);
#ifdef __cplusplus
}
#endif
#endif
