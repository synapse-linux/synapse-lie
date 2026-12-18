/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_NATIVE_F32_DECODE_H
#define LIE_CUDA_NATIVE_F32_DECODE_H
#include "lie/cuda_qwen4exp_scalar_mm.h"
#include "lie/gguf.h"
static inline uint32_t lie_native_f32_decode_enabled(void) {
#if defined(LIE_SPARK_NATIVE_F32_EXACT_BF16_DIAGNOSTIC) && LIE_SPARK_NATIVE_F32_EXACT_BF16_DIAGNOSTIC
    return 1u;
#else
    return 0u;
#endif
}
static inline uint32_t lie_native_f32_decode_shape(const lie_cuda_qwen4exp_scalar_mm_args *a) {
    return a&&a->m==1u&&a->k==2560u&&(a->n==512u||a->n==96u)&&a->weight_type==LIE_GGUF_F32;
}
#ifdef __cplusplus
extern "C" {
#endif
/* Original FP32 operands are validated first. The compact span is an extra
 * immutable certified borrow, not a substitute GGUF dtype or unpriced scratch. */
lie_status lie_cuda_native_f32_exact_validate(
    const lie_cuda_qwen4exp_scalar_mm_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_native_f32_exact_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *,lie_cuda_span,lie_error *);
uint32_t lie_cuda_native_f32_exact_policy(void);
/* Internal numerical continuation, called only after the C17 validator. */
lie_status lie_cuda_native_f32_exact_enqueue_validated(
    const lie_cuda_qwen4exp_scalar_mm_args *,lie_cuda_span,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
