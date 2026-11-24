/* SPDX-License-Identifier: MIT */
#ifndef DEEPSEEK41_POOL2_REFERENCE_H
#define DEEPSEEK41_POOL2_REFERENCE_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Test-only CPU reference for the pinned V4.1 compressed-KV pair pooling
 * operation. The input and output spans are F32 rows. On success, output rows
 * are BF16-rounded F32 values and next_previous_* follows the source kernel's
 * last-even carry rule. All output spans stay unchanged on refusal. This is
 * not a model forward, provider, or CUDA/HIP implementation. */
lie_status lie_deepseek41_pool2_reference(
    const float *kv,size_t kv_count,const float *scores,size_t score_count,
    const float *previous_kv,const float *previous_scores,size_t previous_count,
    uint32_t width,uint32_t rows,uint32_t start,
    float *output,size_t output_capacity,
    float *next_previous_kv,float *next_previous_scores,size_t next_previous_capacity,
    uint32_t *pair_count,lie_error *error);
#ifdef __cplusplus
}
#endif
#endif
