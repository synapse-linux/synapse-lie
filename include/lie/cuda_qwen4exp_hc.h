/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_HC_H
#define LIE_CUDA_QWEN4EXP_HC_H
#include "lie/cuda_qwen4exp_moe.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_HC_GROUPED_ABI 2u
typedef struct {
    uint32_t abi_version, struct_bytes, rows,expert_output_f32;
    void *stream;
    lie_cuda_span h, hout, pss, inject;
    lie_cuda_span expert_outputs, route_weights, logits, fault;
} lie_cuda_qwen4exp_hc_grouped_args;

typedef struct {
    uint64_t h, pss, inject, expert_outputs, route_weights, logits, fault;
} lie_cuda_qwen4exp_hc_grouped_sizes;

/* TensorFold Qwen4Exp grouped MoE write-back. Inputs are BF16 H and inject,
 * expert outputs [rows,11,2560], F32 route weights [rows,11] and packed
 * logits [rows,513]. The first ten outputs are accumulated in route order;
 * the shared branch uses sigmoid(BF16(logits[512])) and the final expert slot.
 * It preserves the separate BF16 roundings for routed sum, shared product,
 * grouped branch, branch*inject and residual add, then writes HOUT and ordered
 * group sums PSS [rows,10,4]. H/HOUT may alias exactly.
 * expert_output_f32=1 selects source CUDA decode: F32 down outputs, all eleven
 * slot-weight FMAs in order, one BF16 branch rounding and one BF16 residual
 * FMA. Zero preserves the preceding BF16 prefill combination above. Both the
 * plain and fused-normalization entries use the same precision contract.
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
