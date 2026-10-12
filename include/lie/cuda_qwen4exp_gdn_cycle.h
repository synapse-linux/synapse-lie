/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_GDN_CYCLE_H
#define LIE_CUDA_QWEN4EXP_GDN_CYCLE_H
#include "lie/cuda_qwen4exp_gdn.h"
#include "lie/cuda_gdn_cycle.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_QWEN4EXP_GDN_PROJECTION_ABI 1u
typedef struct {
    uint32_t abi_version,struct_bytes,rows,input_stride,mode,projection_fused;
    void *stream;
    lie_cuda_qwen4exp_tensor_view qkv,gate,beta,alpha;
    lie_cuda_span x,projected,packed_projection,q8_partials;
} lie_cuda_qwen4exp_gdn_projection_args;
/* Native Q8/F32 projection and packing, independent of serial state geometry.
 * Numerical algorithms and selected source encodings match the serial path.
 * Whole shape/alias/phase/scratch validation precedes submission. This producer
 * is unconditional; source SUPPRESSED outcome requires separate outer proof. */
lie_status lie_cuda_qwen4exp_gdn_projection_validate(
    const lie_cuda_qwen4exp_gdn_projection_args *,lie_error *);
lie_status lie_cuda_qwen4exp_gdn_projection_enqueue(
    const lie_cuda_qwen4exp_gdn_projection_args *,lie_error *);
#define LIE_CUDA_QWEN4EXP_GDN_CYCLE_ABI 2u
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_cuda_qwen4exp_gdn_projection_args projection;
    lie_cuda_gdn_cycle_weights weights;
    lie_cuda_qwen4exp_tensor_view output;
    lie_cuda_span branch_output,guard;
    /* Additional live operands owned by the enclosing layer. They join the
     * cycle's complete retained-state/scratch alias preflight. Exclude spans
     * already listed by this descriptor (projection inputs and branch output). */
    const lie_cuda_span *extra_outer;
    uint32_t extra_outer_count,reserved;
} lie_cuda_qwen4exp_gdn_cycle_args;
/* Native cohort projection -> original retained front/tree/back -> original
 * Q8 output projection. packed_projection in projection must be empty; the
 * bridge binds the canonical P loan returned by the real cycle. Canonical
 * P/OUT come from the real cycle/ticket/layer; callers never fabricate serial
 * state. Y factory timing, pending fold, K/V/G/B
 * retention, replay and delayed convolution commit belong to the shared cycle.
 * The enclosing owner seals/observes/accepts it and publishes model state.
 * Full preflight covers every retained bank/layer before the first projection.
 * Partial submission poisons the cycle and preserves all parents for drain.
 * No allocation, state commit, wait, worker or extra compute queue is added. */
lie_status lie_cuda_qwen4exp_gdn_cycle_validate(lie_cuda_gdn_cycle *,
    lie_pending_rows_ticket,uint32_t layer,const lie_cuda_qwen4exp_gdn_cycle_args *,lie_error *);
lie_status lie_cuda_qwen4exp_gdn_cycle_enqueue(lie_cuda_gdn_cycle *,
    lie_pending_rows_ticket,uint32_t layer,const lie_cuda_qwen4exp_gdn_cycle_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
