/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_LINEAR_CYCLE_INTERNAL_H
#define LIE_CUDA_LINEAR_CYCLE_INTERNAL_H
#include "lie/cuda_linear_cycle.h"
#ifdef __cplusplus
extern "C" {
#endif
void lie_cuda_linear_cycle_writebacks(const lie_cuda_linear_cycle_args *,lie_cuda_hc_writeback_args [3]);
lie_status lie_cuda_linear_cycle_check(const lie_cuda_linear_cycle_args *,lie_cuda_span,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
