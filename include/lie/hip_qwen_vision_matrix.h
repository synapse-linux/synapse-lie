/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_VISION_MATRIX_H
#define LIE_HIP_QWEN_VISION_MATRIX_H
#include "lie/qwen_vision_matrix.h"
#ifdef __cplusplus
extern "C" {
#endif
/* The existing BLAS handle/queue are borrowed until checked close. Only Lt
 * vendor resources live in the C17-owned context/plan storage. */
lie_status lie_hip_qwen_vision_matrix_open(void *stream,void *blas,
    lie_qwen_vision_matrix_observe,void *observer,
    const lie_matrix_runtime_options *,lie_matrix_runtime **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
