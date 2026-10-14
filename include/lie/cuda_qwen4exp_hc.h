/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_HC_H
#define LIE_CUDA_QWEN4EXP_HC_H
#include "lie/cuda_qwen4exp_moe.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_HC_GROUPED_ABI 4u
/* Linked writeback selector: 0 retained path, 1 decode rows1..8, 2 all phases/rows. */
uint32_t lie_cuda_qwen4exp_hc_writeback_variant(void);
typedef struct {
    uint32_t abi_version, struct_bytes, rows,expert_output_f32;
    lie_cuda_qmm_mode mode;
    void *stream;
    lie_cuda_span h, hout, pss, inject;
    lie_cuda_span expert_outputs, route_weights, logits, fault;
} lie_cuda_qwen4exp_hc_grouped_args;

typedef struct {
    uint64_t h, pss, inject, expert_outputs, route_weights, logits, fault;
} lie_cuda_qwen4exp_hc_grouped_sizes;

/* TensorFold Qwen4Exp grouped MoE write-back. Inputs are BF16 H and inject,
 * expert outputs [rows,11,2560], F32 route weights [rows,11] and packed
 * logits [rows,513]. Router weights include the final shared-expert slot.
 * Both phases accumulate all eleven slot-weight FMAs in F32 route order,
 * round the branch once to BF16 and apply one BF16 residual FMA, then write
 * HOUT and ordered group sums PSS [rows,10,4]. H/HOUT may alias exactly.
 * expert_output_f32=1 selects F32 down storage for source CUDA decode;
 * zero selects BF16 down storage for prefill. Logits retain their borrowed
 * descriptor/validation contract; write-back does not recompute shared gating.
 * Plain and fused-normalization entries have the same precision contract.
 * A nonzero immutable device fault suppresses every read/write. All spans and
 * the stream are borrowed through completion; submission does not wait or allocate. */
lie_status lie_cuda_qwen4exp_hc_grouped_layout(
    const lie_cuda_qwen4exp_hc_grouped_args *,
    lie_cuda_qwen4exp_hc_grouped_sizes *, lie_error *);
lie_status lie_cuda_qwen4exp_hc_grouped_validate(
    const lie_cuda_qwen4exp_hc_grouped_args *, lie_cuda_qwen4exp_hc_grouped_sizes *,
    lie_error *);
lie_status lie_cuda_qwen4exp_hc_grouped_enqueue(
    const lie_cuda_qwen4exp_hc_grouped_args *, lie_error *);

#ifdef __cplusplus
}
#endif
#endif
