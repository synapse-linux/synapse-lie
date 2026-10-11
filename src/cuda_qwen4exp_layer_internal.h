/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_LAYER_INTERNAL_H
#define LIE_CUDA_QWEN4EXP_LAYER_INTERNAL_H
#include "lie/cuda_qwen4exp_recurrent_layer.h"
#include "lie/cuda_qwen4exp_attention_layer.h"
/* Private same-stream decoder continuations; no public ABI or host wait. */
lie_status lie_cuda_qwen4exp_recurrent_layer_continue_enqueue(
    const lie_cuda_qwen4exp_recurrent_layer_args *,uint32_t,
    const lie_cuda_qwen4exp_hc_readout_args *,lie_error *);
lie_status lie_cuda_qwen4exp_attention_layer_continue_enqueue(
    const lie_cuda_qwen4exp_attention_layer_args *,uint32_t,
    const lie_cuda_qwen4exp_hc_readout_args *,lie_error *);
#endif
