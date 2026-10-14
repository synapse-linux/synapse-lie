/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN4EXP_WORKSPACE_BIND_INTERNAL_H
#define LIE_QWEN4EXP_WORKSPACE_BIND_INTERNAL_H
#include "lie/cuda_qwen4exp_workspace.h"
/* Private transactional staging, owned and budgeted by the C17 runtime.
 * Exclusive synchronous loan: no alias with descriptors and no pointer escape.
 * All layer copies are assigned before use; prior scratch contents are inert.
 * A non-NULL prepared layout must have been planned from these exact decoder
 * descriptors by this owner, with no intervening descriptor mutation. It is
 * still validated against the workspace. Public callers use the wrapper. */
typedef union {
    lie_cuda_qwen4exp_recurrent_layer_args recurrent;
    lie_cuda_qwen4exp_attention_layer_args attention;
} lie_qwen4exp_workspace_bind_stage;
lie_status lie_qwen4exp_workspace_decoder_bind_staged(
    const lie_cuda_qwen4exp_decoder_args *,
    lie_cuda_qwen4exp_hc_readout_args *,lie_cuda_qwen4exp_ple_args *,
    const lie_cuda_qwen4exp_workspace *,
    const lie_cuda_qwen4exp_workspace_layout *,
    lie_qwen4exp_workspace_bind_stage *,uint32_t,lie_error *);
#endif
