/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_LINEAR_LAYER_H
#define LIE_CUDA_LINEAR_LAYER_H
#include "lie/cuda_hc_prompt.h"
#include "lie/cuda_gdn_block.h"
#include "lie/cuda_moe.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_LINEAR_LAYER_ABI 1u
enum { LIE_LINEAR_MOE_FAULT=1u,LIE_LINEAR_STATE_NONFINITE=2u,LIE_LINEAR_CONV_NONFINITE=4u,LIE_LINEAR_OUTPUT_NONFINITE=8u,LIE_LINEAR_PSS_NONFINITE=16u,LIE_LINEAR_UPSTREAM=32u };
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_cuda_hc_args attention_hc,mlp_hc;
    lie_cuda_gdn_block_args gdn;
    lie_cuda_moe_args moe;
    lie_cuda_span input,output,output_pss,status;
} lie_cuda_linear_layer_args;
/* Complete one-sequence linear decoder layer, without PLE. Input residual
 * streams and input GDN states are immutable; output and GDN states are private
 * candidates. Both HCs require injection, common rows/dims/streams/low/epsilon/
 * mode; every operation uses one stream. gdn.input consumes attention_hc's
 * mixed/sums, and moe consumes mlp_hc's mixed; moe.output must be zero.
 * All other spans must be disjoint, including weights/scratch across stages.
 * output_pss is F32 [rows,dims/256,streams]; status is an aligned device U32.
 * No allocation, host wait, extra thread or state publication. */
lie_status lie_cuda_linear_layer_validate(const lie_cuda_linear_layer_args *,lie_error *);
/* Enqueue: input/PSS -> HC -> projected GDN -> residual/PSS -> HC -> MoE pairs
 * -> guarded residual/PSS -> candidate finite check. MoE combination is fused
 * into writeback; the GDN input reuses HC sums. After successful completion,
 * status==0 is required before using any candidate, including recurrent state.
 * On MoE fault, final writeback is suppressed. On other numeric faults, output
 * may be written but is invalid. Failed/cancelled enqueue still pins all spans.
 * This is not yet a model executor/shared completion-ticket implementation. */
lie_status lie_cuda_linear_layer_enqueue(const lie_cuda_linear_layer_args *,lie_error *);
/* Immutable aligned upstream U32, disjoint from all canonical spans. Nonzero
 * suppresses numerical operand reads/writes; guard is never reset.
 * Keep guard and operands alive/immutable through device completion.
 * A nonzero guard publishes LIE_LINEAR_UPSTREAM as the final layer status. */
lie_status lie_cuda_linear_layer_guard_validate(const lie_cuda_linear_layer_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_linear_layer_guard_enqueue(const lie_cuda_linear_layer_args *,lie_cuda_span,lie_error *);
/* Explicit prompt policy for attention_hc then mlp_hc. Active profiles
 * permit omitted HC UP intermediates. Every tiled loan must be disjoint from
 * both HCs, the entire layer and the immutable upstream guard. No new wait,
 * allocation, thread, state publication or guard reset. NULL retains old APIs. */
lie_status lie_cuda_linear_layer_prompt_guard_validate(const lie_cuda_linear_layer_args *,const lie_cuda_hc_prompt_profile [2],lie_cuda_span,lie_error *);
lie_status lie_cuda_linear_layer_prompt_guard_enqueue(const lie_cuda_linear_layer_args *,const lie_cuda_hc_prompt_profile [2],lie_cuda_span,lie_error *);
/* Independent owner-qualified write/norm selection for both HC blocks.
 * Existing prompt/guard APIs retain released writeback/normalization. */
lie_status lie_cuda_linear_layer_write_norm_prompt_guard_enqueue(const lie_cuda_linear_layer_args *,const lie_cuda_hc_prompt_profile [2],uint32_t,lie_cuda_span,lie_error *);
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
lie_status lie_cuda_linear_layer_deferred_validate(const lie_cuda_linear_layer_args *,const lie_cuda_hc_writeback_args *,const lie_cuda_hc_prompt_profile [2],uint32_t,lie_cuda_span,lie_error *);
lie_status lie_cuda_linear_layer_deferred_enqueue(const lie_cuda_linear_layer_args *,const lie_cuda_hc_writeback_args *,const lie_cuda_hc_prompt_profile [2],uint32_t,lie_cuda_span,lie_cuda_hc_writeback_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
