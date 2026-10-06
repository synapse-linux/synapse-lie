/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_ATTN_LAYER_H
#define LIE_CUDA_ATTN_LAYER_H
#include "lie/cuda_hc_prompt.h"
#include "lie/cuda_attn_block.h"
#include "lie/cuda_moe.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_ATTN_LAYER_ABI 1u
enum { LIE_ATTN_LAYER_BRANCH=1u,LIE_ATTN_LAYER_MOE=2u,LIE_ATTN_LAYER_OUTPUT=4u,LIE_ATTN_LAYER_PSS=8u,LIE_ATTN_LAYER_UPSTREAM=16u };
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_cuda_hc_args attention_hc,mlp_hc;
    lie_cuda_attn_block_args attention;
    lie_cuda_moe_args moe;
    lie_cuda_span input,output,output_pss,status;
} lie_cuda_attn_layer_args;
/* Complete one-sequence attention decoder layer, without PLE. HCs require
 * injection/common geometry, mode, epsilon and stream. Attention input consumes
 * first HC mixed/sums; MoE consumes second HC mixed and defers combination.
 * Input residual and committed cache prefix are immutable; append/cache/output
 * are candidates. All other used spans (97 canonical) must be disjoint.
 * Status is aligned U32[1]; output_pss F32[rows,dims/256,streams]. */
lie_status lie_cuda_attn_layer_validate(const lie_cuda_attn_layer_args *,lie_error *);
/* C17 submission: copy/PSS -> HC -> attention -> guarded residual/PSS ->
 * guarded HC -> guarded MoE pairs -> guarded residual/PSS -> candidate check.
 * Upstream failure suppresses all downstream numerical reads/writes; MoE
 * bookkeeping is invalidated. Require successful completion AND zero status
 * before any publication. Even cancelled/failed submissions retain all spans.
 * No allocation, host wait, extra thread or token-frontier mutation. */
lie_status lie_cuda_attn_layer_enqueue(const lie_cuda_attn_layer_args *,lie_error *);
/* Immutable aligned upstream U32, disjoint from all canonical spans. Nonzero
 * suppresses numerical operand reads/writes; guard is never reset. Attention
 * control position remains a valid initialized frontier, even on upstream fault.
 * Keep guard and operands alive/immutable through device completion.
 * A nonzero guard publishes LIE_ATTN_LAYER_UPSTREAM as the final layer status. */
lie_status lie_cuda_attn_layer_guard_validate(const lie_cuda_attn_layer_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_attn_layer_guard_enqueue(const lie_cuda_attn_layer_args *,lie_cuda_span,lie_error *);
/* Explicit prompt policy for attention_hc then mlp_hc. Active profiles
 * permit omitted HC UP intermediates. Every tiled loan must be disjoint from
 * both HCs, the entire layer and the immutable upstream guard. No new wait,
 * allocation, thread, state publication or guard reset. NULL retains old APIs. */
lie_status lie_cuda_attn_layer_prompt_guard_validate(const lie_cuda_attn_layer_args *,const lie_cuda_hc_prompt_profile [2],lie_cuda_span,lie_error *);
lie_status lie_cuda_attn_layer_prompt_guard_enqueue(const lie_cuda_attn_layer_args *,const lie_cuda_hc_prompt_profile [2],lie_cuda_span,lie_error *);
/* Independent owner-qualified write/norm selection for both HC blocks.
 * Existing prompt/guard APIs retain released writeback/normalization. */
lie_status lie_cuda_attn_layer_write_norm_prompt_guard_enqueue(const lie_cuda_attn_layer_args *,const lie_cuda_hc_prompt_profile [2],uint32_t,lie_cuda_span,lie_error *);
/* Additive mutable/deferred flow. H/input/output and PSS are exact aliases;
 * both HC stages share their mutable workspace except independent injections.
 * Weights, branch scratch, guards and unrelated roles stay disjoint. incoming
 * is NULL at the first layer/after PLE, otherwise a borrowed preceding branch.
 * The first HC consumes it before shared scratch can be reused. The new MoE
 * is NOT written back: pending receives its descriptor only after successful
 * submission/check enqueue. On failure pending is unchanged, and all loans
 * remain pinned through drain/retirement. Status refers to the recurrent/cache
 * candidate, pre-MoE residual/PSS and branch/plan faults; no final residual is
 * published by this API. No allocation, host wait, thread or state commit.
 * The old immutable/full-layer APIs retain their original alias contracts. */
lie_status lie_cuda_attn_layer_deferred_validate(const lie_cuda_attn_layer_args *,const lie_cuda_hc_writeback_args *,const lie_cuda_hc_prompt_profile [2],uint32_t,lie_cuda_span,lie_error *);
lie_status lie_cuda_attn_layer_deferred_enqueue(const lie_cuda_attn_layer_args *,const lie_cuda_hc_writeback_args *,const lie_cuda_hc_prompt_profile [2],uint32_t,lie_cuda_span,lie_cuda_hc_writeback_args *,lie_error *);
/* Original multi attention inside the same deferred HC/MoE contract. Validate
 * all additional HOST/DEVICE tables, positions and every cache loan against
 * both HCs, projection/gate, MoE, residual/status and optional profile scratch
 * before the first submission. The new MoE remains deferred; pending is written
 * only after all submissions succeed. Caller retains every immutable binding
 * and cache loan through actual completion, including partial failure. No
 * allocation, wait, worker, upload, frontier change or HTTP dependency. */
lie_status lie_cuda_attn_layer_deferred_multi_validate(const lie_cuda_attn_layer_args *,const lie_cuda_attn_multi_binding *,const lie_cuda_hc_writeback_args *,const lie_cuda_hc_prompt_profile [2],uint32_t,lie_cuda_span,lie_error *);
lie_status lie_cuda_attn_layer_deferred_multi_enqueue(const lie_cuda_attn_layer_args *,const lie_cuda_attn_multi_binding *,const lie_cuda_hc_writeback_args *,const lie_cuda_hc_prompt_profile [2],uint32_t,lie_cuda_span,lie_cuda_hc_writeback_args *,lie_error *);
/* Actual per-stream cache extents inside the original deferred layer order.
 * Capacity/table/cache/position loans cannot alias the consumed prior branch.
 * pending is a disjoint aligned HOST output, unchanged on every refusal/failure;
 * no accepted state is published. Retain all borrowed loans through drain. */
lie_status lie_cuda_attn_layer_deferred_multi_storage_validate(const lie_cuda_attn_layer_args *,const lie_cuda_attn_multi_storage_binding *,const lie_cuda_hc_writeback_args *,const lie_cuda_hc_prompt_profile [2],uint32_t,lie_cuda_span,lie_error *);
lie_status lie_cuda_attn_layer_deferred_multi_storage_enqueue(const lie_cuda_attn_layer_args *,const lie_cuda_attn_multi_storage_binding *,const lie_cuda_hc_writeback_args *,const lie_cuda_hc_prompt_profile [2],uint32_t,lie_cuda_span,lie_cuda_hc_writeback_args *,lie_error *);
/* Original single-sequence text prefill inside the same deferred HC/MoE flow.
 * Actual cache capacity is independent of fixed attention workspace stride.
 * Prior released scratch may be reused; cache/position loans remain retained.
 * pending is disjoint HOST output and stays unchanged on refusal/failure. */
lie_status lie_cuda_attn_layer_deferred_prefill_storage_validate(const lie_cuda_attn_layer_args *,uint32_t,const lie_cuda_hc_writeback_args *,const lie_cuda_hc_prompt_profile [2],uint32_t,lie_cuda_span,lie_error *);
lie_status lie_cuda_attn_layer_deferred_prefill_storage_enqueue(const lie_cuda_attn_layer_args *,uint32_t,const lie_cuda_hc_writeback_args *,const lie_cuda_hc_prompt_profile [2],uint32_t,lie_cuda_span,lie_cuda_hc_writeback_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
