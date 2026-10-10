/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_GATHER_INTERNAL_H
#define LIE_CUDA_GATHER_INTERNAL_H
#include "lie/cuda_gather.h"
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_gather_i64_launch(const lie_cuda_gather_args *,const lie_cuda_gather_sizes *,lie_error *);
lie_status lie_cuda_gather_bf16_launch(const lie_cuda_gather_args *,const lie_cuda_gather_sizes *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
