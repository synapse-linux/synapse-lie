/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_FFN_INTERNAL_H
#define LIE_CUDA_QWEN4EXP_FFN_INTERNAL_H
#include "lie/cuda_qwen4exp_ffn.h"
/* The producer must have enqueued fused branch write/norm on this stream. */
lie_status lie_cuda_qwen4exp_ffn_from_norm_enqueue(
    const lie_cuda_qwen4exp_ffn_args *,lie_error *);
/* Optional next-layer normalization is produced by grouped writeback. */
lie_status lie_cuda_qwen4exp_ffn_continue_enqueue(
    const lie_cuda_qwen4exp_ffn_args *,uint32_t,
    const lie_cuda_qwen4exp_hc_readout_args *,lie_error *);
#endif
