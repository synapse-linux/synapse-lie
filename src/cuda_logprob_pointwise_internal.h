/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_LOGPROB_POINTWISE_INTERNAL_H
#define LIE_CUDA_LOGPROB_POINTWISE_INTERNAL_H
#include "lie/cuda_logprob_pointwise.h"
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_logprob_pointwise_launch(const lie_cuda_logprob_pointwise_args *,const lie_cuda_logprob_pointwise_sizes *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
