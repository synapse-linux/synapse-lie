/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_RECURRENT_LAYER_H
#define LIE_CUDA_QWEN4EXP_RECURRENT_LAYER_H
#include "lie/cuda_qwen4exp_ffn.h"
#include "lie/cuda_qwen4exp_gdn.h"
#include "lie/cuda_qwen4exp_gdn_cycle.h"
#include "lie/cuda_qwen4exp_hc_branch.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_QWEN4EXP_RECURRENT_LAYER_ABI 10u
#define LIE_CUDA_QWEN4EXP_GDN_MULTI_BINDING_ABI 1u
typedef struct {
    uint32_t abi_version,struct_bytes,cycle_layer,reserved;
    lie_cuda_gdn_cycle *owner;
    lie_pending_rows_ticket ticket;
    lie_cuda_gdn_cycle_weights weights;
    lie_cuda_span guard;
} lie_cuda_qwen4exp_gdn_multi_binding;
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_cuda_qwen4exp_hc_readout_args attention_readout;
    lie_cuda_qwen4exp_gdn_args recurrent;
    lie_cuda_qwen4exp_hc_branch_args attention_writeback;
    lie_cuda_qwen4exp_ffn_args ffn;
    /* Optional retained TensorFold GDN cycle for a joined decode cohort. */
    const lie_cuda_qwen4exp_gdn_multi_binding *multi_cycle;
} lie_cuda_qwen4exp_recurrent_layer_args;
typedef struct {
    lie_cuda_qwen4exp_hc_readout_sizes attention_readout;
    lie_cuda_qwen4exp_gdn_sizes recurrent;
    lie_cuda_qwen4exp_hc_branch_sizes attention_writeback;
    lie_cuda_qwen4exp_ffn_sizes ffn;
} lie_cuda_qwen4exp_recurrent_layer_sizes;
/* Full recurrent AR layer composition: attention HC readout -> GDN -> single
 * branch HC write-back -> FFN/MoE -> grouped HC write-back. Components submit
 * to the same ordered stream. The caller still owns status inspection, GDN
 * state-bank commit and all loans through actual completion. */
lie_status lie_cuda_qwen4exp_recurrent_layer_validate(
    const lie_cuda_qwen4exp_recurrent_layer_args *,
    lie_cuda_qwen4exp_recurrent_layer_sizes *,lie_error *);
lie_status lie_cuda_qwen4exp_recurrent_layer_enqueue(
    const lie_cuda_qwen4exp_recurrent_layer_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
