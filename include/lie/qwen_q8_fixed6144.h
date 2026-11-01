/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_Q8_FIXED6144_H
#define LIE_QWEN_Q8_FIXED6144_H
#include "lie/qwen_vector.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Private ordinary-AR comparison over original Q8_0 weights/Q8_1 input.
 * The shared caller must supply non-MTP semantics; rows==1 is insufficient.
 * No ownership, allocation, GPU access or default admission is implied. */
typedef struct {
    const void *weights, *input;
    float *output;
    size_t weight_bytes, input_bytes, output_bytes;
} lie_qwen_q8_fixed6144_binding;
bool lie_qwen_q8_fixed6144_plan_make(const lie_qwen_dense_request *,
    bool ordinary_decode, lie_qwen_vector_plan *);
bool lie_qwen_q8_fixed6144_bind(const lie_qwen_q8_fixed6144_binding *,
    const lie_qwen_dense_request *, bool ordinary_decode, lie_qwen_vector_plan *);
#if defined(LIE_QWEN_Q8_FIXED6144_DIAGNOSTIC) && LIE_QWEN_Q8_FIXED6144_DIAGNOSTIC
/* Enqueue-only borrowed spans,0 success,-1 invalid,-3 HIP enqueue error.
 * The original control is the existing native vector entry. */
int lie_hip_qwen_q8_fixed6144(const lie_qwen_q8_fixed6144_binding *,
    const lie_qwen_dense_request *, bool ordinary_decode, void *stream);
#endif
#ifdef __cplusplus
}
#endif
#endif
