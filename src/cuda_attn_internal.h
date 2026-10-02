/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_ATTN_INTERNAL_H
#define LIE_CUDA_ATTN_INTERNAL_H
#include "lie/cuda_attn_block.h"
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_attn_block_check(const lie_cuda_attn_block_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
