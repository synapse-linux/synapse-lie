/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_GRAMMAR_OPS_INTERNAL_H
#define LIE_CUDA_GRAMMAR_OPS_INTERNAL_H
#include "lie/cuda_grammar_ops.h"
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_grammar_point_launch(const lie_cuda_grammar_point_args *,const lie_cuda_grammar_point_sizes *,lie_error *);
lie_status lie_cuda_grammar_index_launch(const lie_cuda_grammar_index_args *,const lie_cuda_grammar_index_sizes *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
