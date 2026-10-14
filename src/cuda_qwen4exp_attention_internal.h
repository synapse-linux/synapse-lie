/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_ATTENTION_INTERNAL_H
#define LIE_CUDA_QWEN4EXP_ATTENTION_INTERNAL_H
#include "lie/cuda_qwen4exp_attention.h"
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_qwen4exp_attention_pack_enqueue(
    uint32_t rows,lie_cuda_span q,lie_cuda_span k,lie_cuda_span v,
    lie_cuda_span index_q,lie_cuda_span index_k,lie_cuda_span packed,
    lie_cuda_span upstream_status,void *stream,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
