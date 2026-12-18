/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_Q8_GDN_PREFILL_H
#define LIE_CUDA_Q8_GDN_PREFILL_H

#include "lie/cuda_q8_0_mm.h"
#include "lie/cuda_qwen4exp_weights.h"

#define LIE_Q8_GDN_PREFILL_M 2048u
#define LIE_Q8_GDN_PREFILL_N 16384u
#define LIE_Q8_GDN_PREFILL_K 2560u
#define LIE_Q8_GDN_OUTPUT_N 2560u
#define LIE_Q8_GDN_OUTPUT_K 6144u
#define LIE_Q8_GDN_PREFILL_RAW_BYTES (UINT64_C(16384)*80u*34u)
#define LIE_Q8_GDN_PREFILL_OPERAND_BYTES (UINT64_C(16384)*2560u*2u)
#define LIE_Q8_GDN_PREFILL_WORKSPACE_BYTES (UINT64_C(32)*1024u*1024u)
#define LIE_Q8_GDN_PREFILL_CAPTURE_X_BYTES (UINT64_C(2048)*2560u*2u)
#define LIE_Q8_GDN_PREFILL_CAPTURE_Y_BYTES (UINT64_C(2048)*16384u*2u)
#define LIE_Q8_GDN_PREFILL_CAPTURE_BYTES \
    (LIE_Q8_GDN_PREFILL_CAPTURE_X_BYTES+LIE_Q8_GDN_PREFILL_CAPTURE_Y_BYTES)

static inline int lie_cuda_q8_gdn_prefill_shape(uint32_t n,uint32_t k) {
    return (n==LIE_Q8_GDN_PREFILL_N&&k==LIE_Q8_GDN_PREFILL_K)||
           (n==LIE_Q8_GDN_OUTPUT_N&&k==LIE_Q8_GDN_OUTPUT_K);
}
static inline uint64_t lie_cuda_q8_gdn_raw_bytes(uint32_t n,uint32_t k) {
    return (uint64_t)n*(k/32u)*34u;
}
static inline uint64_t lie_cuda_q8_gdn_operand_bytes(uint32_t n,uint32_t k) {
    return (uint64_t)n*k*2u;
}

#ifdef __cplusplus
extern "C" {
#endif

/* One uploaded original Q8 bundle, converted to the BF16 multiplicands of
 * the existing Tensor Core path. The model owner keeps the raw bytes. */
lie_status lie_cuda_q8_gdn_prefill_prepare(lie_cuda_span,lie_cuda_span,uint32_t,uint32_t,void *,lie_error *);
lie_status lie_cuda_q8_gdn_prefill_enqueue(const lie_cuda_q8_0_mm_args *,
    void *,lie_cuda_span,lie_cuda_span,lie_error *);
lie_status lie_cuda_qwen4exp_weights_gdn_prefill(lie_cuda_qwen4exp_weights *,
    const lie_cuda_q8_0_mm_args *,lie_error *);

#ifdef __cplusplus
}
#endif
#endif
