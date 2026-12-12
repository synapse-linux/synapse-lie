/* SPDX-License-Identifier: MIT */
#include "cuda_qsa_refine_arena.h"
#include <stdio.h>
static lie_status bad(lie_error *e,lie_status rc,const char *text) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",text);
    return rc;
}
int lie_cuda_qsa_refine_prefill_regime(uint32_t mode,uint32_t rows,
    uint32_t context,uint32_t capacity) {
    return mode==LIE_CUDA_QMM_PREFILL&&rows==256u&&context>=131328u&&
        context<=262144u&&context%256u==0u&&capacity>=context&&capacity<=262144u;
}
static lie_status layout(const lie_cuda_qsa_score_args *q,
    const lie_cuda_qsa_select_args *s,lie_cuda_qsa_refine_args *a,
    lie_cuda_qsa_refine_sizes *z,uint64_t *score_bytes,uint64_t *total,lie_error *e) {
    if(!q||!s||!a||!z||!score_bytes||!total||
       q->scores.data!=s->scores.data||q->scores.bytes!=s->scores.bytes)
        return bad(e,LIE_INVALID,"Mismatched QSA refinement arena loans");
    *a=(lie_cuda_qsa_refine_args){.abi_version=LIE_CUDA_QSA_REFINE_ABI,
        .struct_bytes=sizeof(*a),.score=*q,.select=*s};
    lie_cuda_qsa_score_sizes qs;
    lie_status rc=lie_cuda_qsa_score_layout(q,&qs,e);if(rc!=LIE_OK)return rc;
    /* Layout is metadata-only. Matching null scratch views avoid inventing a
     * backing span before the real workspace owner has admitted its budget. */
    a->score.scores=a->select.scores=(lie_cuda_span){0};
    rc=lie_cuda_qsa_refine_layout(a,z,e);if(rc!=LIE_OK)return rc;
    if(qs.scores>UINT64_MAX-z->total_bytes)
        return bad(e,LIE_RESOURCE_LIMIT,"QSA refinement arena size overflows");
    *score_bytes=qs.scores;*total=qs.scores+z->total_bytes;
    return LIE_OK;
}
lie_status lie_cuda_qsa_refine_arena_layout(const lie_cuda_qsa_score_args *q,
    const lie_cuda_qsa_select_args *s,uint64_t *bytes,lie_error *e) {
    if(!bytes)return bad(e,LIE_INVALID,"Missing QSA refinement arena size");
    lie_cuda_qsa_refine_args a;lie_cuda_qsa_refine_sizes z;uint64_t score=0,total=0;
    lie_status rc=layout(q,s,&a,&z,&score,&total,e);
    if(rc==LIE_OK)*bytes=total;
    return rc;
}
lie_status lie_cuda_qsa_refine_arena_bind(const lie_cuda_qsa_score_args *q,
    const lie_cuda_qsa_select_args *s,lie_cuda_span guard,
    lie_cuda_qsa_refine_args *out,lie_error *e) {
    if(!out)return bad(e,LIE_INVALID,"Missing QSA refinement arena output");
    lie_cuda_qsa_refine_args a;lie_cuda_qsa_refine_sizes z;uint64_t score=0,total=0;
    lie_status rc=layout(q,s,&a,&z,&score,&total,e);if(rc!=LIE_OK)return rc;
    uintptr_t base=(uintptr_t)q->scores.data;
    if(!base||base%4u||total>SIZE_MAX||total>UINTPTR_MAX-base||
       q->scores.bytes>SIZE_MAX||q->scores.bytes>UINTPTR_MAX-base)
        return bad(e,LIE_INVALID,"Invalid QSA refinement arena extent");
    if(total>q->scores.bytes)
        return bad(e,LIE_BUFFER_SMALL,"Short owned QSA refinement arena");
    a.score.scores=a.select.scores=(lie_cuda_span){q->scores.data,score};
    uint64_t at=score;
#define VIEW(field) a.field=(lie_cuda_span){(void*)(base+(uintptr_t)at),z.field};at+=z.field
    VIEW(absolute);VIEW(unsafe);VIEW(candidates);VIEW(candidate_counts);VIEW(routes);
#undef VIEW
    a.upstream=guard;
    rc=lie_cuda_qsa_refine_validate(&a,&z,e);if(rc!=LIE_OK)return rc;
    *out=a;return LIE_OK;
}
