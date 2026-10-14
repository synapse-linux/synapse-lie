/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_INDEX_INTERNAL_H
#define LIE_CUDA_INDEX_INTERNAL_H
#include "lie/cuda_index.h"
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_index_i64_launch(const lie_cuda_index_args *,const lie_cuda_index_sizes *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
