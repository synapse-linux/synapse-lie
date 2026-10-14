/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_TOPK_INTERNAL_H
#define LIE_CUDA_TOPK_INTERNAL_H
#include "lie/cuda_topk.h"
#ifdef __cplusplus
extern "C" {
#endif
enum {LIE_TOPK_SINGLE=0,LIE_TOPK_FILL=1,LIE_TOPK_DIGIT_COUNTS=2,LIE_TOPK_CUMSUM=3,
      LIE_TOPK_WITHIN=4,LIE_TOPK_KTH_COUNTS=5,LIE_TOPK_SCAN_WITHIN=6,
      LIE_TOPK_SCAN_KTH=7,LIE_TOPK_GATHER=8,LIE_TOPK_SORT=9};
typedef struct {uint32_t op,scalar_bytes;int32_t current_bit;uint32_t ping;uint64_t desired_mask;lie_cuda_topk_sort_sizes sort;} lie_cuda_topk_step;
lie_status lie_cuda_topk_scan_check(const lie_cuda_topk_scan_plan *,lie_error *);
lie_status lie_cuda_topk_launch(const lie_cuda_topk_args *,const lie_cuda_topk_sizes *,
    const lie_cuda_topk_step *,lie_error *);
lie_status lie_cuda_topk_i64_launch(const lie_cuda_topk_args *,const lie_cuda_topk_sizes *,
    const lie_cuda_topk_step *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
