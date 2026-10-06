/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_CYCLE_H
#define LIE_CUDA_QWEN_CYCLE_H
#include "lie/cuda_qwen_state.h"
#include "lie/cuda_gdn_cycle.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Additive original multi-decode state owner. Old state create/plan retain
 * eager candidate semantics. This plan includes bounded per-layer projections,
 * both retained pending scratch banks, tables, completion and host metadata.
 * The state owns their arena and stream; no graph/HTTP owner supplies lifetime.
 * One stable sequence per owner, prompt chunks followed by decode windows.
 * Returning to prefill after decode is refused before numerical submission.
 * That transition requires original mixed-round/pending-fold integration. */
lie_status lie_cuda_qwen_cycle_plan(const lie_qwen_mlx_config *,const lie_cuda_qwen_state_options *,lie_cuda_qwen_state_sizes *,lie_error *);
lie_status lie_cuda_qwen_cycle_plan_reserved(const lie_qwen_mlx_config *,const lie_cuda_qwen_state_options *,uint32_t reserve_positions,lie_cuda_qwen_state_sizes *,lie_error *);
lie_status lie_cuda_qwen_cycle_create_reserved(const lie_qwen_mlx_config *,const lie_cuda_qwen_state_options *,uint32_t reserve_positions,lie_cuda_qwen_state **,lie_error *);
/* Same original pending-round owner, with additive dynamic cache state.
 * Fixed GDN workspace is unchanged; actual cache growth must precede begin.
 * Plans include maximum cache pool/relocation admission, not residency. */
lie_status lie_cuda_qwen_cycle_plan_dynamic_reserved(const lie_qwen_mlx_config *,const lie_cuda_qwen_state_options *,uint32_t reserve_positions,lie_cuda_qwen_state_sizes *,lie_error *);
lie_status lie_cuda_qwen_cycle_create_dynamic_reserved(const lie_qwen_mlx_config *,const lie_cuda_qwen_state_options *,uint32_t reserve_positions,lie_cuda_qwen_state **,lie_error *);
/* Same original cycle/operands on a pinned shared allocator/compute queue. */
lie_status lie_cuda_qwen_cycle_create_dynamic_shared_reserved(const lie_qwen_mlx_config *,const lie_cuda_qwen_state_options *,uint32_t,lie_cuda_memory *,lie_cuda_qwen_state **,lie_error *);
lie_status lie_cuda_qwen_cycle_create(const lie_qwen_mlx_config *,const lie_cuda_qwen_state_options *,lie_cuda_qwen_state **,lie_error *);
/* ACTIVE matching ticket, once per window, before graph holds/submission.
 * selected=0 means legacy eager state; selected=1 means owned original path.
 * Prefill keeps the existing qualified original chain. Decode binds original
 * pending tables to selected recurrent/convolution state, independently of
 * PLE candidate parity. Close state only after every graph loan retires. */
lie_status lie_cuda_qwen_cycle_begin(lie_cuda_qwen_state *,lie_cuda_qwen_state_ticket,uint32_t prefill,uint32_t *selected,lie_error *);
lie_status lie_cuda_qwen_cycle_layer(lie_cuda_qwen_state *,lie_cuda_qwen_state_ticket,uint32_t linear_layer,const lie_cuda_gdn_cycle_weights *,lie_cuda_gdn_round_args *,lie_error *);
lie_status lie_cuda_qwen_cycle_enqueue(lie_cuda_qwen_state *,lie_cuda_qwen_state_ticket,uint32_t linear_layer,const lie_cuda_gdn_round_args *,lie_cuda_span guard,lie_error *);
/* Immutable owner/core observation for complete pending-state evidence.
 * Includes selected recurrent/convolution spans, scratch parity and held rows.
 * Metadata views never authorize early state publication or numerical reuse. */
lie_status lie_cuda_qwen_cycle_snapshot(lie_cuda_qwen_state *,lie_pending_rows_status *,uint32_t *selected_bank,lie_error *);
/* Ordinary state seal/poll/resolve manage this path. Decode accept starts a
 * second event frontier and returns COMMITTING. Poll nonblockingly until IDLE;
 * only that completion advances position/history/PLE parity. Cancellation of
 * delivery after admission cannot undo the convolution or pending acceptance.
 * Neither recurrent nor convolution bank flips at decode acceptance. */
#ifdef __cplusplus
}
#endif
#endif
