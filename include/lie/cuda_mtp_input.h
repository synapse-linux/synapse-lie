/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MTP_INPUT_H
#define LIE_CUDA_MTP_INPUT_H
#include "lie/cuda_embedding.h"
#include "lie/cuda_rmsnorm.h"
#include "lie/cuda_qwen_buffers.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_cuda_embedding_args embedding;
    lie_cuda_rmsnorm_args norm[2];
    lie_cuda_qmm_args fc[2];
    lie_cuda_stream_add_args add;
} lie_cuda_mtp_input_args;
/* Complete original mtp_compute input sequence: embed(copies1), whole-row
 * normE+fcE, whole-wide normH+reshape(rows*streams,hidden)+fcH, BF16 stream add.
 * Validate the complete chain and canonical aliases before the first enqueue.
 * No State update, allocation, wait or CPU forward. Failed/partial submission
 * retains all loans until the caller's checked completion/drain. Numerical
 * acceptance requires actual GPU/original comparison; HOST tests prove wiring.
 * The MTP attention/MoE/mixer/head and draft/cut policy follow this stage. */
lie_status lie_cuda_mtp_input_validate(const lie_cuda_mtp_input_args *,lie_error *);
lie_status lie_cuda_mtp_input_enqueue(const lie_cuda_mtp_input_args *,lie_error *);
/* Borrow a pinned resident store and held original buffer view; caller owns
 * both through completion. status borrows four disjoint U32s: embedding,
 * normE, normH, stream-add. Final status is status+12; optional upstream is an
 * immutable disjoint U32. Bind touches metadata only and changes no outputs
 * on refusal. Uses MIXED/XS_MIXED for normE, matching unchanged original. */
lie_status lie_cuda_qwen_mtp_input_bind(const lie_cuda_qwen_weights *,const lie_cuda_qwen_buffers_view *,uint32_t rows,
    lie_cuda_span status,lie_cuda_span upstream,lie_cuda_mtp_input_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
