/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_Q8_SHORT_H
#define LIE_QWEN_Q8_SHORT_H
#include "lie/qwen_vector.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Q8_0 weights, existing Q8_1 activation layout, two/three input columns.
 * Each wave still owns one complete output row; only block grouping changes.
 * Reuse original vector eligibility/index bounds. No allocation or staging.
 * Refusal leaves the plan untouched. HC and gated routes remain separate. */
typedef struct {
 uint32_t rows,m,k,input_stride,output_waves,grid_x,threads;
} lie_qwen_q8_short_plan;
bool lie_qwen_q8_short_plan_make(size_t rows,size_t m,size_t k,
    uint32_t output_waves,lie_qwen_q8_short_plan *);
#ifdef __cplusplus
}
#endif
#endif
