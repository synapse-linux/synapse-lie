/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_HC_READOUT_H
#define LIE_CUDA_QWEN4EXP_HC_READOUT_H
#include "lie/cuda_qwen4exp_weights.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_HC_READOUT_ABI 7u
typedef struct {
    uint32_t abi_version, struct_bytes, rows, has_inject,mode;
    float epsilon;
    void *stream;
    lie_cuda_qwen4exp_tensor_view norm, down, up, inject_weight;
    lie_cuda_span h, pss, normed, down_logits, inject_logits;
    lie_cuda_span activations, up_output, mixed, injection;
    lie_cuda_span q8_partials;
} lie_cuda_qwen4exp_hc_readout_args;
static inline lie_cuda_qwen4exp_hc_readout_args lie_cuda_qwen4exp_hc_readout_resolve(
    lie_cuda_qwen4exp_hc_readout_args a) {
    a.down=lie_cuda_qwen4exp_hc_weight_phase(a.down,a.mode);
    a.up=lie_cuda_qwen4exp_hc_weight_phase(a.up,a.mode);
    if(a.has_inject)a.inject_weight=lie_cuda_qwen4exp_hc_weight_phase(a.inject_weight,a.mode);
    return a;
}
typedef struct {
    uint64_t norm_weight_bytes, down_weight_bytes, up_weight_bytes, inject_weight_bytes;
    uint64_t h_bytes, pss_bytes, normed_bytes, down_logits_bytes, inject_logits_bytes;
    uint64_t activation_bytes, up_output_bytes, mixed_bytes, injection_bytes;
} lie_cuda_qwen4exp_hc_readout_sizes;

/* Eligibility for the isolated fused-kernel numerical fixture. The model
 * readout dispatcher uses Spark-derived Tensor Core Q8_0 projections instead
 * of this scalar fused path. */
int lie_cuda_qwen4exp_hc_readout_fused_eligible(
    const lie_cuda_qwen4exp_hc_readout_args *);
/* Source-geometry eligibility for Tensor Core up projection + ordered mix.
 * The full readout validator checks all loans before dispatch. */
int lie_cuda_qwen4exp_hc_readout_q8_upmix_eligible(
    const lie_cuda_qwen4exp_hc_readout_args *);
int lie_cuda_qwen4exp_hc_readout_upmix_eligible(
    const lie_cuda_qwen4exp_hc_readout_args *);

/* Qwen4Exp hyper-connection readout for D=2560/S=4/LOW=320. Norm weights may
 * use the source flat [D*S] vector or the equivalent [D,S] view. It preserves
 * source tensor encodings: Q8_0 dense projections use the direct Q8 operator;
 * F16/BF16/F32 views remain in their source representation. The split F16
 * inject projection is combined with down activation when has_inject is set;
 * the final HC mixer leaves it clear and uses only down/up. Up/mix produces
 * BF16 block input and, when enabled, BF16 per-stream gates. Optional injection
 * weights/logits/output must be fully empty when disabled. Q8_0/F16 up projections
 * use the DS4 Spark eight-lane-per-stream fused up/mix for single-row decode;
 * prefill and other row counts use Spark Tensor Core arithmetic and mixing,
 * with 32x128 prefill and 16x64 short-row/fallback tiles. Their up_output span may be
 * empty; a supplied span records the BF16 intermediate for numeric checks.
 * F16 weights retain their original bytes. Tensor Core execution uses two
 * BF16 components and two prefetch stages, with native recomputation for
 * exceptional values. Decode directly loads F16 vectors and uses upstream's
 * XOR reductions, preserving the BF16 activation/gate/product boundaries.
 * BF16/F32 up formats require that span and retain separate operators. Down
 * projections use the shared dense dispatcher. All workspaces are caller-owned,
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
