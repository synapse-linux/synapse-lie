/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_FFN_H
#define LIE_CUDA_QWEN4EXP_FFN_H
#include "lie/cuda_qwen4exp_hc.h"
#include "lie/cuda_qwen4exp_hc_readout.h"
#include "lie/cuda_qwen4exp_moe.h"
#ifdef __cplusplus
extern "C" {
#endif

#define LIE_CUDA_QWEN4EXP_FFN_ABI 4u
typedef struct {
    uint32_t abi_version, struct_bytes;
    lie_cuda_qwen4exp_hc_readout_args readout;
    lie_cuda_qwen4exp_moe_args moe;
    lie_cuda_qwen4exp_hc_grouped_args grouped_writeback;
} lie_cuda_qwen4exp_ffn_args;
typedef struct {
    lie_cuda_qwen4exp_hc_readout_sizes readout;
    lie_cuda_qwen4exp_moe_sizes moe;
    lie_cuda_qwen4exp_hc_grouped_sizes grouped_writeback;
} lie_cuda_qwen4exp_ffn_sizes;

/* Complete Qwen4Exp FFN subgraph: HC readout -> Q8_0/shared and routed
 * IQ2_XXS/Q2_K MoE -> grouped HC write-back. The model's H/PSS workspaces are
 * updated in place after all readers of the old values have been submitted.
 * All components use one stream; caller zeros status before submission and
 * retains every source/workspace loan through completion. */
lie_status lie_cuda_qwen4exp_ffn_validate(
    const lie_cuda_qwen4exp_ffn_args *, lie_cuda_qwen4exp_ffn_sizes *, lie_error *);
lie_status lie_cuda_qwen4exp_ffn_enqueue(
    const lie_cuda_qwen4exp_ffn_args *, lie_error *);

#ifdef __cplusplus
}
#endif
#endif
