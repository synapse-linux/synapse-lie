/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_WORKSPACE_H
#define LIE_CUDA_QWEN4EXP_WORKSPACE_H
#include "lie/cuda_memory.h"
#include "lie/cuda_qmm.h"
#include "lie/cuda_qwen4exp_decoder.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_WORKSPACE_ABI 1u
#define LIE_CUDA_QWEN4EXP_WORKSPACE_LIMIT 256u
typedef struct {
    uint32_t id,first_use,last_use,alignment;
    uint64_t bytes;
} lie_cuda_qwen4exp_workspace_request;
typedef struct {
    lie_cuda_qwen4exp_workspace_request request;
    uint64_t offset;
} lie_cuda_qwen4exp_workspace_entry;
typedef struct {
    uint32_t abi_version,struct_bytes,entry_count,reserved;
    uint64_t total_bytes;
    lie_cuda_qwen4exp_workspace_entry entries[LIE_CUDA_QWEN4EXP_WORKSPACE_LIMIT];
} lie_cuda_qwen4exp_workspace_layout;
typedef struct lie_cuda_qwen4exp_workspace lie_cuda_qwen4exp_workspace;

/* Plans one contiguous scratch arena by interval coloring. Requests whose
 * inclusive stream-use intervals do not overlap may share bytes; overlapping
 * requests receive disjoint aligned regions. IDs are unique and stable, so
 * callers can bind each operator's temporary span after planning. Persistent
 * H/PSS, recurrent-state candidates, attention KV/index caches, statuses and
 * source weights must not be submitted as scratch requests. */
lie_status lie_cuda_qwen4exp_workspace_layout_make(
    const lie_cuda_qwen4exp_workspace_request *,uint32_t,
    lie_cuda_qwen4exp_workspace_layout *,lie_error *);
lie_status lie_cuda_qwen4exp_workspace_layout_validate(
    const lie_cuda_qwen4exp_workspace_layout *,lie_error *);
lie_status lie_cuda_qwen4exp_workspace_layout_view(
    const lie_cuda_qwen4exp_workspace_layout *,lie_cuda_span,uint32_t,
    lie_cuda_span *,lie_error *);

/* The owner holds the shared CUDA queue pin for its lifetime. Its stream is
 * the queue that must order every use of returned spans. A failed create may
 * return a nonnull partial owner when a CUDA allocation or pin still needs
 * checked retirement. Close only after the caller has completed every kernel
 * borrowing the arena; retirement itself does not wait for device work. */
lie_status lie_cuda_qwen4exp_workspace_create(
    lie_cuda_memory *,const lie_cuda_qwen4exp_workspace_layout *,
    lie_cuda_qwen4exp_workspace **,lie_error *);
lie_status lie_cuda_qwen4exp_workspace_stream(
    const lie_cuda_qwen4exp_workspace *,void **,lie_error *);
lie_status lie_cuda_qwen4exp_workspace_view(
    const lie_cuda_qwen4exp_workspace *,uint32_t,lie_cuda_span *,lie_error *);
/* Accepts a capacity superset by stable request ID: each owner span must have
 * enough bytes/alignment and an interval enclosing the forward request.
 * Returns BUFFER_SMALL when a valid workspace needs replacement. */
lie_status lie_cuda_qwen4exp_workspace_require_layout(
    const lie_cuda_qwen4exp_workspace *,const lie_cuda_qwen4exp_workspace_layout *,lie_error *);
lie_status lie_cuda_qwen4exp_workspace_close(
    lie_cuda_qwen4exp_workspace **,lie_error *);

/* Plans and binds the transient decoder scratch from the operator planners.
 * The returned layout covers the largest GDN, QSA, MoE and PLE temporaries
 * across all scheduled layers plus final-head up-projection scratch. Layer-family
 * requests may reuse bytes because the composer submits them serially to one
 * stream. The device PLE
 * WORDS staging plane has an extended interval from the initial H2D upload
 * through the metadata-positioned PLE layer, so it cannot alias earlier layer
 * scratch. Persistent attention caches, GDN state/candidates, H/PSS, pinned
 * host gather buffers, and sticky statuses remain caller-owned. Bind after
 * original weights/state are bound and before decoder validation/enqueue. */
lie_status lie_cuda_qwen4exp_workspace_decoder_plan(
    const lie_cuda_qwen4exp_decoder_args *,lie_cuda_qwen4exp_workspace_layout *,lie_error *);
lie_status lie_cuda_qwen4exp_workspace_decoder_bind(
    const lie_cuda_qwen4exp_decoder_args *,lie_cuda_qwen4exp_hc_readout_args *,
    lie_cuda_qwen4exp_ple_args *,const lie_cuda_qwen4exp_workspace *,lie_error *);

#ifdef __cplusplus
}
#endif
#endif
