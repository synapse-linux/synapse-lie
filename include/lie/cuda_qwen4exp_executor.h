/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_EXECUTOR_H
#define LIE_CUDA_QWEN4EXP_EXECUTOR_H
#include "lie/executor.h"
#include "lie/cuda_qwen4exp_admission.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Owner-only diagnostic of the admitted shared-core policy and weight sizes.
 * No CUDA call, wait, state change or pointer loan. Output is unchanged on
 * refusal. The policy describes admitted choices, not per-kernel hit counts. */
lie_status lie_cuda_qwen4exp_model_policy_snapshot(lie_model *,
    lie_cuda_qwen4exp_admission_options *,lie_cuda_qwen4exp_weights_sizes *,
    lie_error *);
/* Host-only, owner-thread snapshot. Dispatch counts cover this model owner's
 * lifetime; graph counters cover the currently live runtime (zero if absent).
 * Snapshot before final-frontier materialization to exclude its extra forward.
 * No counter reset, device wait, allocation or numerical state mutation. */
typedef struct {
    lie_qwen4exp_dispatch_profile dispatch;
    lie_cuda_qwen4exp_weights_state weights;
    lie_qwen4exp_graph_profile graphs;
    uint32_t live_runtime;
} lie_cuda_qwen4exp_execution_profile;
lie_status lie_cuda_qwen4exp_model_profile_snapshot(lie_model *,
    lie_cuda_qwen4exp_execution_profile *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
