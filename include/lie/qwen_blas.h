/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_BLAS_H
#define LIE_QWEN_BLAS_H
#include "lie/matrix_runtime.h"
#ifdef __cplusplus
extern "C" {
#endif
enum {LIE_QWEN_BLAS_F32=1,LIE_QWEN_BLAS_LT,LIE_QWEN_BLAS_HALF,LIE_QWEN_BLAS_HC_BK256};
/* Canonical original/unquantized storage: F32=0,F16=1,BF16=30. Pure policy;
 * no library search, timing, workspace or activation conversion. */
lie_status lie_qwen_blas_plan_make(uint32_t storage,uint32_t m,uint32_t n,uint32_t k,lie_matrix_plan *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
