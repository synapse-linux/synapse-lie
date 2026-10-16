/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_MATRIX_H
#define LIE_HIP_QWEN_MATRIX_H
#include "lie/qwen_blas.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Vendor types stay private. Context/plan storage and lifetime are owned C17;
 * library-internal allocations are opaque, excluded from host metadata bytes. */
lie_status lie_hip_qwen_matrix_open(void *stream,const lie_matrix_runtime_options *,lie_matrix_runtime **,lie_error *);
bool lie_hip_qwen_hc_down_bk256_f16(const void *weights,const void *input,float *out,
    size_t rows,size_t m,size_t k,void *stream);
#ifdef __cplusplus
}
#endif
#endif
