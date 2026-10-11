/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_DECODER_H
#define LIE_CUDA_QWEN4EXP_DECODER_H
#include "lie/cuda_qwen4exp_attention_layer.h"
#include "lie/cuda_qwen4exp_ple.h"
#include "lie/cuda_qwen4exp_recurrent_layer.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_DECODER_ABI 1u
typedef struct {
    uint32_t abi_version,struct_bytes,kind;
    union {
        lie_cuda_qwen4exp_recurrent_layer_args *recurrent;
        lie_cuda_qwen4exp_attention_layer_args *attention;
    } operation;
} lie_cuda_qwen4exp_decoder_layer;
typedef struct {
    uint32_t abi_version,struct_bytes,rows,layer_count;
    const lie_qwen4exp_gguf *model;
    const lie_cuda_qwen4exp_decoder_layer *layers;
    /* Required for this Qwen4Exp profile; table rows are gathered and staged
     * by the caller before enqueue, then the PLE runs before its declared layer. */
    const lie_cuda_qwen4exp_ple_args *ple;
} lie_cuda_qwen4exp_decoder_args;
typedef struct {
    uint32_t rows,layer_count,ple_layer;
    lie_cuda_qwen4exp_ple_sizes ple;
} lie_cuda_qwen4exp_decoder_sizes;

/* Ordered 48-layer TensorFold decoder stack. The validated model schedule
 * selects GDN versus QSA per layer; exactly one PLE is inserted before the
 * metadata-declared zero-based layer. Every subgraph uses the same caller
 * stream and shared mutable H/PSS spans. Scratch may be reused between layers once
 * its prior enqueue is ordered before the next. This is the decoder only:
 * token embedding, final HC mixer/head, GPU row gather, status aggregation,
 * state commit and candidate publication remain with the model/session owner.
 * No allocation, device wait, worker or model-weight conversion occurs here. */
lie_status lie_cuda_qwen4exp_decoder_validate(
    const lie_cuda_qwen4exp_decoder_args *,lie_cuda_qwen4exp_decoder_sizes *,lie_error *);
lie_status lie_cuda_qwen4exp_decoder_enqueue(
    const lie_cuda_qwen4exp_decoder_args *,lie_error *);

#ifdef __cplusplus
}
#endif
#endif
