/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_REDUCE_INTERNAL_H
#define LIE_CUDA_REDUCE_INTERNAL_H
#include "lie/cuda_reduce.h"
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_reduce_launch(const lie_cuda_reduce_args *,const lie_cuda_reduce_sizes *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
