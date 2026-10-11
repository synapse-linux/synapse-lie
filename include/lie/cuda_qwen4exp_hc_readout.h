/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_HC_READOUT_H
#define LIE_CUDA_QWEN4EXP_HC_READOUT_H
#include "lie/cuda_qwen4exp_weights.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_HC_READOUT_ABI 2u
typedef struct {
    uint32_t abi_version, struct_bytes, rows, has_inject;
    float epsilon;
    void *stream;
    lie_cuda_qwen4exp_tensor_view norm, down, up, inject_weight;
    lie_cuda_span h, pss, normed, down_logits, inject_logits;
    lie_cuda_span activations, up_output, mixed, injection;
} lie_cuda_qwen4exp_hc_readout_args;
typedef struct {
    uint64_t norm_weight_bytes, down_weight_bytes, up_weight_bytes, inject_weight_bytes;
    uint64_t h_bytes, pss_bytes, normed_bytes, down_logits_bytes, inject_logits_bytes;
    uint64_t activation_bytes, up_output_bytes, mixed_bytes, injection_bytes;
} lie_cuda_qwen4exp_hc_readout_sizes;

/* Select the adapted fused decode path only for small-row Q8_0 down/up
 * matrices and the model's optional F16 injection. The implementation keeps
 * source encodings and falls back for every other valid format/shape. */
int lie_cuda_qwen4exp_hc_readout_fused_eligible(
    const lie_cuda_qwen4exp_hc_readout_args *);

/* Qwen4Exp hyper-connection readout for D=2560/S=4/LOW=320. Norm weights may
 * use the source flat [D*S] vector or the equivalent [D,S] view. It preserves
 * source tensor encodings: Q8_0 dense projections use the direct Q8 operator;
 * F16/BF16/F32 views remain in their source representation. The split F16
 * inject projection is combined with down activation when has_inject is set;
 * the final HC mixer leaves it clear and uses only down/up. Up/mix produces
 * BF16 block input and, when enabled, BF16 per-stream gates. Optional injection
 * weights/logits/output must be fully empty when disabled. Small-row Q8_0
 * down/up with optional F16 injection use the adapted two-stage decode fusion;
 * all other valid rows and formats retain the separate operators. The fused
 * plan omits the transient up-output span. All workspaces are caller-owned,
 * disjoint, and remain borrowed through completion on the stream. */
lie_status lie_cuda_qwen4exp_hc_readout_plan(
    const lie_cuda_qwen4exp_hc_readout_args *, lie_cuda_qwen4exp_hc_readout_sizes *, lie_error *);
lie_status lie_cuda_qwen4exp_hc_readout_validate(
    const lie_cuda_qwen4exp_hc_readout_args *, lie_cuda_qwen4exp_hc_readout_sizes *, lie_error *);
lie_status lie_cuda_qwen4exp_hc_readout_enqueue(
    const lie_cuda_qwen4exp_hc_readout_args *, lie_error *);

#ifdef __cplusplus
}
#endif
#endif
