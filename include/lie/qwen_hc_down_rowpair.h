/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_HC_DOWN_ROWPAIR_H
#define LIE_QWEN_HC_DOWN_ROWPAIR_H
#include "lie/qwen_matrix.h"
#include <stdbool.h>
#include <stddef.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Private ordinary-AR operator: original F16 weights, F32 input/output.
 * Two OUTPUT rows share each input read; this is not two token rows or MTP.
 * Borrowed spans remain live until stream completion. No default admission. */
typedef struct {
    const void *weights;
    const float *input;
    float *output;
    size_t weight_bytes, input_bytes, output_bytes;
} lie_qwen_hc_down_rowpair_binding;
typedef struct { unsigned grid_x, threads; } lie_qwen_hc_down_rowpair_plan;
bool lie_qwen_hc_down_rowpair_bind(const lie_qwen_hc_down_rowpair_binding *,
    const lie_qwen_dense_request *, bool ordinary_decode,
    lie_qwen_hc_down_rowpair_plan *);
#if defined(LIE_QWEN_HC_DOWN_ROWPAIR_DIAGNOSTIC) && LIE_QWEN_HC_DOWN_ROWPAIR_DIAGNOSTIC
/* 0 success; -1 refused before enqueue; -3 HIP enqueue failure. */
int lie_hip_qwen_hc_down_rowpair(const lie_qwen_hc_down_rowpair_binding *,
    const lie_qwen_dense_request *, bool ordinary_decode, void *stream);
#endif
#ifdef __cplusplus
}
#endif
#endif
