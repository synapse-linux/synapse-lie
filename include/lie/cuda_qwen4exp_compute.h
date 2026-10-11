/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_COMPUTE_H
#define LIE_CUDA_QWEN4EXP_COMPUTE_H
#include "lie/cuda_qwen4exp_decoder.h"
#include "lie/cuda_qwen4exp_embedding.h"
#include "lie/cuda_qwen4exp_head.h"
#include "lie/cuda_qwen4exp_status.h"
#include "lie/cuda_qwen4exp_workspace.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_COMPUTE_ABI 3u
typedef struct {
    uint32_t abi_version,struct_bytes;
    const lie_qwen4exp_gguf *model;
    const lie_cuda_qwen4exp_weights *weights;
    /* Embedding and final-head weight views are bound from model+weights. Bind
     * original layer weights, begin the Qwen state window, then call
     * lie_cuda_qwen4exp_compute_bind_state for its ticket to connect IDs, row
     * counts, cache banks, H/PSS and the selected final-head slice. Plan/create
     * decoder workspace and bind transient scratch before validation/enqueue.
     * `ple_words_host` is the pinned host result of the SSD table gather. The
     * split runtime can enqueue embedding and pre-PLE layers while the gather
     * is in flight, then queues H2D before the metadata-declared PLE layer.
     * Before model work, enqueue clears every recurrent GDN status word on the
     * same stream. Keep that host buffer, state/workspace owners and logits
     * alive through stream completion, seal and resolve. Logits remain
     * caller-owned. */
    lie_cuda_qwen4exp_embedding_args embedding;
    lie_cuda_qwen4exp_decoder_args decoder;
    lie_cuda_qwen4exp_head_args head;
    lie_cuda_span ple_words_host;
    /* One device U32 receiving the OR of embedding, PLE, all 36 recurrent-GDN
     * numerical words, all 48 MoE words and the 12 separate QSA gate words,
     * ready for state seal (98 sources total for the pinned profile). */
    lie_cuda_span completion_status;
} lie_cuda_qwen4exp_compute_args;
typedef struct {
    lie_cuda_qwen4exp_embedding_sizes embedding;
    lie_cuda_qwen4exp_decoder_sizes decoder;
    lie_cuda_qwen4exp_head_sizes head;
    lie_cuda_qwen4exp_status_sizes status;
} lie_cuda_qwen4exp_compute_sizes;

/* C17 forward composition: staged SSD PLE rows -> H2D upload -> original-format
 * token lookup -> ordered 48-layer
 * GDN/QSA+MoE stack with metadata-positioned PLE -> final HC mixer/vocabulary
 * head. PLE rows must already be gathered/staged. A prefill caller may request
 * either every row or only the final row; state commit, sampling and publication
 * remain with the session owner. The completion_status OR is queued after
 * logits and can be passed to state seal. Success means submission only. */
lie_status lie_cuda_qwen4exp_compute_validate(const lie_cuda_qwen4exp_compute_args *,
    lie_cuda_qwen4exp_compute_sizes *,lie_error *);
/* Begin a forward while the PLE SSD gather is outstanding. This enqueues GDN
 * status resets, token embedding and every layer before the metadata PLE layer. */
lie_status lie_cuda_qwen4exp_compute_enqueue_before_ple(
    const lie_cuda_qwen4exp_compute_args *,lie_error *);
/* Queue the gathered host rows to the PLE device WORDS plane on an independent
 * transfer stream. The host and device spans remain borrowed until transfer
 * completion. This is for an owner that will record an event on `upload_stream`
 * and make the compute stream wait on that event before submitting the suffix. */
lie_status lie_cuda_qwen4exp_compute_enqueue_ple_upload(
    const lie_cuda_qwen4exp_compute_args *,void *upload_stream,lie_error *);
/* Continue after the caller has ordered completion of the PLE upload before
 * the compute stream. Inserts PLE, finishes the decoder/head and queues the
 * aggregate completion status; it does not enqueue a second H2D copy. */
lie_status lie_cuda_qwen4exp_compute_enqueue_after_ple_upload(
    const lie_cuda_qwen4exp_compute_args *,lie_error *);
/* Convenience continuation for one stream: uploads the gathered rows on the
 * compute stream and then inserts PLE and the remaining decoder/head work. */
lie_status lie_cuda_qwen4exp_compute_enqueue_from_ple(
    const lie_cuda_qwen4exp_compute_args *,lie_error *);
lie_status lie_cuda_qwen4exp_compute_enqueue(const lie_cuda_qwen4exp_compute_args *,
    lie_error *);

#ifdef __cplusplus
}
#endif
#endif
