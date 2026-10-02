/* SPDX-License-Identifier: MIT */
#include "cuda_attn_internal.h"
static lie_status enqueue(const lie_cuda_attn_block_args *a,int summed,lie_error *e) {
    lie_status s=lie_cuda_attn_block_validate(a,e);if (s!=LIE_OK) return s;
    s=summed?lie_cuda_qmm_enqueue_summed(&a->input,e):lie_cuda_qmm_enqueue(&a->input,e);if (s!=LIE_OK) return s;
    s=lie_cuda_attn_prep_enqueue(&a->prep,e);if (s!=LIE_OK) return s;
    s=lie_cuda_qsa_score_guarded_enqueue(&a->index,a->prep.status,e);if (s!=LIE_OK) return s;
    s=lie_cuda_qsa_select_guarded_enqueue(&a->selection,a->index.pool_status,a->index.row_status,e);if (s!=LIE_OK) return s;
    s=lie_cuda_attention_enqueue(&a->attention,e);if (s!=LIE_OK) return s;
    s=lie_cuda_attn_gate_enqueue(&a->gate,e);if (s!=LIE_OK) return s;
    s=lie_cuda_qmm_guarded_enqueue_summed(&a->output,a->gate.status,e);if (s!=LIE_OK) return s;
    return lie_cuda_attn_block_check(a,e);
}
lie_status lie_cuda_attn_block_enqueue(const lie_cuda_attn_block_args *a,lie_error *e) { return enqueue(a,0,e); }
lie_status lie_cuda_attn_block_enqueue_summed(const lie_cuda_attn_block_args *a,lie_error *e) { return enqueue(a,1,e); }
