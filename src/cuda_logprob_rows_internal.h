/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_LOGPROB_ROWS_INTERNAL_H
#define LIE_CUDA_LOGPROB_ROWS_INTERNAL_H
#include "lie/cuda_logprob_rows.h"
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_logprob_rows_launch(const lie_cuda_logprob_rows_args *,const lie_cuda_logprob_rows_sizes *,lie_error *);
lie_status lie_cuda_logprob_rows_gather_launch(const lie_cuda_logprob_rows_gather_args *,const lie_cuda_logprob_rows_gather_sizes *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
