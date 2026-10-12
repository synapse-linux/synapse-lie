/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_DECODER_H
#define LIE_CUDA_QWEN4EXP_DECODER_H
#include "lie/cuda_qwen4exp_attention_layer.h"
#include "lie/cuda_qwen4exp_ple.h"
#include "lie/cuda_qwen4exp_recurrent_layer.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_DECODER_ABI 8u
typedef struct {
    uint32_t abi_version,struct_bytes,kind;
    union {
        lie_cuda_qwen4exp_recurrent_layer_args *recurrent;
        lie_cuda_qwen4exp_attention_layer_args *attention;
    } operation;
} lie_cuda_qwen4exp_decoder_layer;
typedef struct {
    uint32_t abi_version,struct_bytes,rows,layer_count,mode;
    const lie_qwen4exp_gguf *model;
    const lie_cuda_qwen4exp_decoder_layer *layers;
    /* Required for this Qwen4Exp profile. The prefix may enqueue before the
     * table gather completes; rows must be staged before enqueue_from_ple. */
    const lie_cuda_qwen4exp_ple_args *ple;
    /* Optional per-request tail/prefix/status binding. When present, ple must
     * point to ple_cohort->layer; the single-state binder refuses this route. */
    const lie_cuda_qwen4exp_ple_cohort_args *ple_cohort;
} lie_cuda_qwen4exp_decoder_args;
typedef struct {
    uint32_t rows,layer_count,ple_layer;
    lie_cuda_qwen4exp_ple_sizes ple;
} lie_cuda_qwen4exp_decoder_sizes;

/* Ordered 48-layer TensorFold decoder stack. The validated model schedule
 * selects GDN versus QSA per layer; exactly one PLE is inserted before the
 * metadata-declared zero-based layer. Every subgraph uses the same caller
 * stream and shared mutable H/PSS spans. The decoder computes ordered PSS from
 * H before layer0 and recomputes it after PLE changes H; callers need not
 * initialize PSS for a fresh embedding window. Scratch may be reused between layers once
 * its prior enqueue is ordered before the next. This is the decoder only:
 * token embedding, final HC mixer/head, GPU row gather, status aggregation,
 * state commit and candidate publication remain with the model/session owner.
 * No allocation, device wait, worker or model-weight conversion occurs here. */
lie_status lie_cuda_qwen4exp_decoder_validate(
    const lie_cuda_qwen4exp_decoder_args *,lie_cuda_qwen4exp_decoder_sizes *,lie_error *);
/* Split enqueue around the metadata-positioned PLE layer. The first half can
 * run while its SSD row gather is still in flight; the second half inserts
 * PLE before that layer and queues every remaining layer. Both retain the
 * caller's single-stream ordering and validate the complete graph. */
lie_status lie_cuda_qwen4exp_decoder_enqueue_before_ple(
    const lie_cuda_qwen4exp_decoder_args *,lie_error *);
lie_status lie_cuda_qwen4exp_decoder_enqueue_from_ple(
    const lie_cuda_qwen4exp_decoder_args *,lie_error *);
lie_status lie_cuda_qwen4exp_decoder_enqueue(
    const lie_cuda_qwen4exp_decoder_args *,lie_error *);

#ifdef __cplusplus
}
#endif
#endif
