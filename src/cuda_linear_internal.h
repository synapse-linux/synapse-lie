/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_LINEAR_INTERNAL_H
#define LIE_CUDA_LINEAR_INTERNAL_H
#include "lie/cuda_linear_layer.h"
#ifdef __cplusplus
extern "C" {
#endif
void lie_cuda_linear_writebacks(const lie_cuda_linear_layer_args *,lie_cuda_hc_writeback_args [3]);
lie_status lie_cuda_linear_check(const lie_cuda_linear_layer_args *,lie_error *);
lie_status lie_cuda_linear_guard_check(const lie_cuda_linear_layer_args *,lie_cuda_span,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
