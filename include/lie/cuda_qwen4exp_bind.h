/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_BIND_H
#define LIE_CUDA_QWEN4EXP_BIND_H
#include "lie/cuda_qwen4exp_decoder.h"
#include "lie/cuda_qwen4exp_weights.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Binds the already allocated 48-layer descriptors to the original resident
 * GGUF tensors. It validates the whole map before changing any descriptor,
 * performs no allocation or device work, and never changes tensor encoding.
 * Ordinary dense projections and the five active QSA projections stay Q8_0;
 * HC and float control tensors retain their declared source format; GDN and
 * PLE convolution weights bind as BF16 and recurrent scalar controls as F32.
 * Only routed gate/up IQ2_XXS and down Q2_K are accepted as Q2 tensors.
 * TensorFold cscale norms bind through the weight owner's derived F32 gamma
 * arena; operation workspaces remain caller-owned. */
lie_status lie_cuda_qwen4exp_decoder_bind_weights(
    const lie_qwen4exp_gguf *, const lie_cuda_qwen4exp_weights *,
    lie_cuda_qwen4exp_decoder_layer *, uint32_t layer_count,
    lie_cuda_qwen4exp_ple_args *, lie_error *);

#ifdef __cplusplus
}
#endif
#endif
