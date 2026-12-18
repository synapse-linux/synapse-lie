/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QSA_PREFILL_TILE_H
#define LIE_CUDA_QSA_PREFILL_TILE_H
#include "cuda_qsa_prefill_variants.h"
#if LIE_SPARK_QSA_REFINE_PREFILL
#include "cuda_qsa_refine_arena.h"
#endif

/* One already bound sequence. Preserve the storage extent separately from
 * the logical tile capacity and pass the same sticky fault through each path. */
static inline lie_status lie_cuda_qsa_tile_enqueue(uint32_t mode,uint32_t variants,
    uint32_t cache_capacity,const lie_cuda_qsa_score_args *q,
    const lie_cuda_qsa_select_args *sel,lie_cuda_span sticky,lie_error *e) {
    lie_status s;
    (void)mode;
    (void)variants;
#if LIE_SPARK_QSA_REFINE_PREFILL
    if((variants&LIE_CUDA_QWEN4EXP_QSA_REFINE)&&
       lie_cuda_qsa_refine_prefill_regime(mode,q->rows,q->context,q->capacity)) {
        lie_cuda_qsa_refine_args joint;
        s=lie_cuda_qsa_refine_arena_bind(q,sel,sticky,&joint,e);
        return s==LIE_OK?lie_cuda_qsa_refine_enqueue(&joint,e):s;
    }
#endif
#if LIE_SPARK_QSA_NATIVE_SCORE
    if(variants&LIE_CUDA_QWEN4EXP_QSA_FULLWARP_SCORE)
        s=lie_cuda_qsa_fullwarp_rows_enqueue(q,cache_capacity,sticky,e);
    else
#endif
        s=lie_cuda_qsa_rows_storage_guarded_enqueue(q,cache_capacity,sticky,e);
    if(s!=LIE_OK)return s;
#if LIE_SPARK_QSA_NATIVE_SELECT
    if(variants&LIE_CUDA_QWEN4EXP_QSA_REGISTER_SELECT)
        return lie_cuda_qsa_register_select_enqueue(sel,q->pool_status,q->row_status,e);
#endif
    return lie_cuda_qsa_select_guarded_enqueue(sel,q->pool_status,q->row_status,e);
}
#endif
