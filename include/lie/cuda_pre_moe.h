/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_PRE_MOE_H
#define LIE_CUDA_PRE_MOE_H
#include "lie/cuda_linear_cycle.h"
#include "lie/cuda_attn_layer.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Original _pre_moe boundary: consume the preceding deferred branch, first
 * HC, GDN/attention and second HC. No expert launch, final layer check, pending
 * publication, allocation, host wait or new accepted-prefix publication.
 * DeltaNet may fold preceding accepted replay into retained recurrent state;
 * partial in-place folds cannot be rolled back or replayed after failure.
 * The creator retains every descriptor, guard, state/cycle/table, weight and
 * scratch loan through the entire subsequent joined MoE and its consumers.
 * Success is ordered submission only. A partial failure requires the same
 * poison/drain handling as a full layer, never replay or early scratch reuse.
 * Full layer geometry (including its admitted MoE workspace) is validated
 * before any submission. These entries do not claim a collective model owner.
 */
lie_status lie_cuda_linear_cycle_pre_moe_enqueue(const lie_cuda_linear_cycle_args *,lie_cuda_gdn_cycle *,lie_pending_rows_ticket,uint32_t,const lie_cuda_hc_writeback_args *,const lie_cuda_hc_prompt_profile [2],uint32_t,lie_cuda_span,lie_error *);
lie_status lie_cuda_linear_layer_pre_moe_enqueue(const lie_cuda_linear_layer_args *,const lie_cuda_hc_writeback_args *,const lie_cuda_hc_prompt_profile [2],uint32_t,lie_cuda_span,lie_error *);
lie_status lie_cuda_attn_layer_multi_storage_pre_moe_enqueue(const lie_cuda_attn_layer_args *,const lie_cuda_attn_multi_storage_binding *,const lie_cuda_hc_writeback_args *,const lie_cuda_hc_prompt_profile [2],uint32_t,lie_cuda_span,lie_error *);
lie_status lie_cuda_attn_layer_prefill_storage_pre_moe_enqueue(const lie_cuda_attn_layer_args *,uint32_t,const lie_cuda_hc_writeback_args *,const lie_cuda_hc_prompt_profile [2],uint32_t,lie_cuda_span,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
