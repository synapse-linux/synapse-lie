/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SORT_INTERNAL_H
#define LIE_CUDA_SORT_INTERNAL_H
#include "lie/cuda_sort.h"
#ifdef __cplusplus
extern "C" {
#endif
enum {LIE_SORT_INPLACE=0,LIE_SORT_FILL_REVERSE=1,LIE_SORT_FILL_PAIRS=2,
      LIE_SORT_PAIRS=3,LIE_SORT_SEGMENT_KEYS=4,LIE_SORT_POSTPROCESS=5,
      LIE_SORT_SEGMENTED_PAIRS=6};
typedef struct {uint32_t op,row;} lie_cuda_sort_step;
lie_status lie_cuda_sort_sdk_check(const lie_cuda_sort_sdk_plan *,lie_error *);
lie_status lie_cuda_sort_launch(const lie_cuda_sort_args *,const lie_cuda_sort_sizes *,
    const lie_cuda_sort_step *,lie_error *);
lie_status lie_cuda_sort_i64_launch(const lie_cuda_sort_args *,const lie_cuda_sort_sizes *,
    const lie_cuda_sort_step *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
