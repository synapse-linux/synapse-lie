/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_ATTENTION_LAYER_H
#define LIE_CUDA_QWEN4EXP_ATTENTION_LAYER_H
#include "lie/cuda_qwen4exp_attention.h"
#include "lie/cuda_qwen4exp_ffn.h"
#include "lie/cuda_qwen4exp_hc_branch.h"
#include "lie/cuda_qwen4exp_hc_readout.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_ATTENTION_LAYER_ABI 9u
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_cuda_qwen4exp_hc_readout_args attention_readout;
    lie_cuda_qwen4exp_attention_args attention;
    /* Optional TensorFold AttnStep binding for a true decode cohort. When
     * present, the attention stage consumes the complete contiguous cohort
     * through per-stream KV/index tables; it never serial-slices the rows. */
    const lie_cuda_attn_multi_storage_binding *multi_storage;
    lie_cuda_qwen4exp_hc_branch_args attention_writeback;
    lie_cuda_qwen4exp_ffn_args ffn;
} lie_cuda_qwen4exp_attention_layer_args;
typedef struct {
    lie_cuda_qwen4exp_hc_readout_sizes attention_readout;
    lie_cuda_qwen4exp_attention_sizes attention;
    lie_cuda_qwen4exp_hc_branch_sizes attention_writeback;
    lie_cuda_qwen4exp_ffn_sizes ffn;
} lie_cuda_qwen4exp_attention_layer_sizes;

/* Full QSA AR layer: HC readout -> sparse attention -> single-branch HC
 * write-back -> FFN/MoE -> grouped HC write-back. All stages submit to one
 * caller-owned ordered stream. The attention gate status is shared with its
 * attention write-back, but must be separate from FFN MoE status because the
 * MoE kernels reset their own sticky word. Aggregate both before publication.
 * Caller owns cache commit and every source/workspace loan through completion. */
lie_status lie_cuda_qwen4exp_attention_layer_validate(
    const lie_cuda_qwen4exp_attention_layer_args *,
    lie_cuda_qwen4exp_attention_layer_sizes *,lie_error *);
lie_status lie_cuda_qwen4exp_attention_layer_enqueue(
    const lie_cuda_qwen4exp_attention_layer_args *,lie_error *);

#ifdef __cplusplus
}
#endif
#endif
