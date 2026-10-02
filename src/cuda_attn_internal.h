/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_ATTN_INTERNAL_H
#define LIE_CUDA_ATTN_INTERNAL_H
#include "lie/cuda_attn_block.h"
#ifdef __cplusplus
extern "C" {
#endif
void lie_cuda_attn_block_spans(const lie_cuda_attn_block_args *,lie_cuda_span [45],uint64_t [45]);
lie_status lie_cuda_attn_block_check(const lie_cuda_attn_block_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
