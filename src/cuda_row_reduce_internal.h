/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_ROW_REDUCE_INTERNAL_H
#define LIE_CUDA_ROW_REDUCE_INTERNAL_H
#include "lie/cuda_row_reduce.h"
#ifdef __cplusplus
extern "C" {
#endif
enum {
    LIE_ROW_MAX_INDEX=0, LIE_ROW_AMAX=1, LIE_ROW_ABS=2,
    LIE_ROW_EQUAL_INFINITY=3, LIE_ROW_MASK_INFINITY=4,
    LIE_ROW_SUBTRACT=5, LIE_ROW_EXP=6, LIE_ROW_SUM=7,
    LIE_ROW_LOG=8, LIE_ROW_ADD=9, LIE_ROW_STEPS=10
};
lie_status lie_cuda_row_reduce_launch(uint32_t,const lie_cuda_row_reduce_args *,
    const lie_cuda_row_reduce_sizes *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
