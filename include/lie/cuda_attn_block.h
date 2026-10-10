/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_ATTN_BLOCK_H
#define LIE_CUDA_ATTN_BLOCK_H
#include "lie/cuda_attn_prep.h"
#include "lie/cuda_attention.h"
#include "lie/cuda_attn_multi.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_ATTN_BLOCK_ABI 1u
enum { LIE_ATTN_BLOCK_PREP=1,LIE_ATTN_BLOCK_INDEX=2,LIE_ATTN_BLOCK_ATTENTION=4,
       LIE_ATTN_BLOCK_GATE=8,LIE_ATTN_BLOCK_PROJECTION=16 };
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_cuda_qmm_args input,output;
    lie_cuda_attn_prep_args prep;
    lie_cuda_qsa_score_args index;
    lie_cuda_qsa_select_args selection;
    lie_cuda_attention_args attention;
    lie_cuda_attn_gate_args gate;
    lie_cuda_span status;
    /* Optional bounded QSA/attention workspace. Zero preserves the full-window
     * path. Projections/preparation/gating remain full-window. tile_control is
     * device U32[2]: temporary position and sticky branch fault mask. */
    uint32_t tile_rows;
    lie_cuda_span tile_control;
} lie_cuda_attn_block_args;
/* One sequence's projected attention branch, with fixed Q24/KV2/D256,
 * index Q4/D128/budget2048/ratio4. Projections share row count/mode/stream;
 * input produces BF16. Output returns input.k columns as BF16 by default.
 * Decode output.output_f32=1 instead retains FP32 [split_k,rows,input.k]
 * slices (requires split_k>1) for ordered reduction/rounding by the next HC.
 * It is not a reduced FP32 matrix. Every slice is validated for capacity,
 * aliases and finite values; prefill refuses this variant. Connections are explicit
 * and validated across every stage; all other used spans must be disjoint.
 * Prep/index append candidate cache rows; committed prefix is immutable.
 * Only successful GPU completion and scalar status==0 authorize any use or
 * publication. Cancellation/partial enqueue failure retains every span.
 * No allocation, host wait, thread or state-frontier mutation. */
lie_status lie_cuda_attn_block_validate(const lie_cuda_attn_block_args *,lie_error *);
lie_status lie_cuda_attn_block_enqueue(const lie_cuda_attn_block_args *,lie_error *);
/* Input group32 sums already produced by an upstream HC/readout stage. */
lie_status lie_cuda_attn_block_enqueue_summed(const lie_cuda_attn_block_args *,lie_error *);
/* Immutable aligned upstream U32, disjoint from all canonical spans. Nonzero
 * suppresses numerical operand reads/writes; guard is never reset. Attention
 * control position remains a valid initialized frontier, even on upstream fault.
 * Keep guard and operands alive/immutable through device completion. */
lie_status lie_cuda_attn_block_guard_validate(const lie_cuda_attn_block_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_attn_block_guard_enqueue(const lie_cuda_attn_block_args *,lie_cuda_span,lie_error *);
lie_status lie_cuda_attn_block_guard_enqueue_summed(const lie_cuda_attn_block_args *,lie_cuda_span,lie_error *);
/* Additive original multi decode composition: input projection -> prep_multi
 * -> pool_multi -> sparse row selection per stream -> chunks_multi/merge_multi
 * -> gate -> output projection -> candidate check. Common block rows cover the
 * contiguous cohort; first cache/position bind stream0 of binding.layer. The
 * block's context is an admission bound; actual bounds come from sealed tables.
 * Decode mode and full-row scratch only (no tile_control). Whole validation
 * includes all streams/layers' cache loans against projection/gate scratch and
 * HOST metadata. Summed input preserves upstream HC reduction; FP32 split-K
 * output preserves deferred writeback. Guard may be empty. No allocation,
 * wait, worker, cache commit or table upload. Old entry points are unchanged. */
lie_status lie_cuda_attn_block_multi_validate(const lie_cuda_attn_block_args *,const lie_cuda_attn_multi_binding *,lie_cuda_span,lie_error *);
lie_status lie_cuda_attn_block_multi_enqueue_summed(const lie_cuda_attn_block_args *,const lie_cuda_attn_multi_binding *,lie_cuda_span,lie_error *);
/* Same decode projection/gate order with exact per-stream actual cache loans,
 * fixed score stride and compact original partials. Full validation precedes
 * submission. No allocation/upload/wait/worker or accepted frontier. */
lie_status lie_cuda_attn_block_multi_storage_validate(const lie_cuda_attn_block_args *,const lie_cuda_attn_multi_storage_binding *,lie_cuda_span,lie_error *);
lie_status lie_cuda_attn_block_multi_storage_enqueue_summed(const lie_cuda_attn_block_args *,const lie_cuda_attn_multi_storage_binding *,lie_cuda_span,lie_error *);
/* Original text prefill with actual single-sequence cache extent, fixed QSA
 * stride and compact partials. Pool once per complete piece, then <=256-row
 * windows with actual end bounds. Global capacity<=2048 skips all QSA work;
 * retained LIE statuses are initialized separately. No allocation/wait/worker
 * or accepted frontier. All operands remain borrowed through completion/drain. */
lie_status lie_cuda_attn_block_prefill_storage_validate(const lie_cuda_attn_block_args *,uint32_t,lie_cuda_span,lie_error *);
lie_status lie_cuda_attn_block_prefill_storage_enqueue_summed(const lie_cuda_attn_block_args *,uint32_t,lie_cuda_span,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
