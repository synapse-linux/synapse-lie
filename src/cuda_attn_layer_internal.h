/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_ATTN_LAYER_INTERNAL_H
#define LIE_CUDA_ATTN_LAYER_INTERNAL_H
#include "lie/cuda_attn_layer.h"
#ifdef __cplusplus
extern "C" {
#endif
void lie_cuda_attn_layer_writebacks(const lie_cuda_attn_layer_args *,lie_cuda_hc_writeback_args [3]);
lie_status lie_cuda_attn_layer_device(const lie_cuda_attn_layer_args *,lie_error *);
lie_status lie_cuda_attn_layer_check(const lie_cuda_attn_layer_args *,lie_error *);
lie_status lie_cuda_attn_layer_guard_check(const lie_cuda_attn_layer_args *,lie_cuda_span,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
