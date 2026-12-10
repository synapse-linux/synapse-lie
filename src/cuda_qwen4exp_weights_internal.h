/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_WEIGHTS_INTERNAL_H
#define LIE_CUDA_QWEN4EXP_WEIGHTS_INTERNAL_H

#include "lie/cuda_qwen4exp_weights.h"

/* Returns the staged GDN arena and code-capture charge already included in
 * the resident estimate. Full runtime admission may decline the optional
 * charge while preserving the general weight budget for packed consumers. */
lie_status lie_cuda_qwen4exp_weights_plan_gdn(
    const lie_qwen4exp_gguf *,const lie_cuda_qwen4exp_weights_options *,
    lie_cuda_qwen4exp_weights_sizes *,uint64_t *gdn_bytes,lie_error *);

lie_status lie_cuda_qwen4exp_weights_create_gdn(
    const lie_qwen4exp_gguf *,lie_direct_reader *,lie_cuda_memory *,
    const lie_cuda_qwen4exp_weights_options *,uint32_t gdn_admitted,
    lie_cuda_qwen4exp_weights **,lie_error *);

#endif
