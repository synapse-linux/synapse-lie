/* SPDX-License-Identifier: MIT */
#include "cuda_qsa_refine.h"
#include <stdio.h>
static lie_status bad(lie_error *e,const char *text) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",text);
    return LIE_INVALID;
}
lie_status lie_cuda_qsa_refine_layout(const lie_cuda_qsa_refine_args *a,
    lie_cuda_qsa_refine_sizes *s,lie_error *e) {
    if(!a||!s||a->abi_version!=LIE_CUDA_QSA_REFINE_ABI||a->struct_bytes!=sizeof(*a))
        return bad(e,"Invalid QSA refinement ABI");
    const lie_cuda_qsa_score_args *q=&a->score;
    const lie_cuda_qsa_select_args *v=&a->select;
    lie_cuda_qsa_score_sizes qs;lie_cuda_qsa_select_sizes vs;
    lie_status rc=lie_cuda_qsa_score_layout(q,&qs,e);
    if(rc!=LIE_OK)return rc;
    rc=lie_cuda_qsa_select_layout(v,&vs,e);if(rc!=LIE_OK)return rc;
    if(q->rows>256u||q->capacity>262144u||q->context<=131072u||q->budget!=2048u||
       v->ratio!=4u||v->budget!=q->budget||v->rows!=q->rows||
       v->capacity!=q->capacity||v->context!=q->context||v->stream!=q->stream||
       v->position.data!=q->position.data||v->position.bytes!=q->position.bytes||
       v->scores.data!=q->scores.data||v->scores.bytes!=q->scores.bytes)
        return bad(e,"Mismatched native QSA refinement stages");
    const uint64_t row=(uint64_t)q->rows*4u;
    *s=(lie_cuda_qsa_refine_sizes){.absolute=qs.scores,.unsafe=row,
        .candidates=(uint64_t)q->rows*2048u*4u,.candidate_counts=row,.routes=row};
    s->total_bytes=s->absolute+s->unsafe+s->candidates+s->candidate_counts+s->routes;
    return LIE_OK;
}
lie_status lie_cuda_qsa_refine_validate(const lie_cuda_qsa_refine_args *a,
    lie_cuda_qsa_refine_sizes *s,lie_error *e) {
    lie_status rc=lie_cuda_qsa_refine_layout(a,s,e);if(rc!=LIE_OK)return rc;
    rc=lie_cuda_qsa_score_guard_validate(&a->score,a->upstream,e);
    if(rc!=LIE_OK)return rc;
    rc=lie_cuda_qsa_select_guard_validate(&a->select,a->score.pool_status,a->score.row_status,e);
    if(rc!=LIE_OK)return rc;
    const lie_cuda_span extra[]={a->absolute,a->unsafe,a->candidates,a->candidate_counts,a->routes};
    const uint64_t need[]={s->absolute,s->unsafe,s->candidates,s->candidate_counts,s->routes};
    for(unsigned i=0;i<5u;++i)if(!extra[i].data||need[i]>extra[i].bytes)
        return bad(e,"Short QSA refinement workspace");
    const lie_cuda_qsa_score_args *q=&a->score;
    const lie_cuda_span spans[]={q->position,q->keys,q->pooled,q->queries,q->scale,
        q->inv_freq,q->rope,q->delta,q->scores,q->pool_status,q->row_status,a->upstream,
        a->select.ids,a->select.counts,a->select.sparse,a->select.status,
        a->absolute,a->unsafe,a->candidates,a->candidate_counts,a->routes};
    for(unsigned i=0;i<sizeof(spans)/sizeof(*spans);++i) {
        uintptr_t p=(uintptr_t)spans[i].data;
        if(!p){if(spans[i].bytes)return bad(e,"Empty QSA refinement loan");continue;}
        if(p%4u||spans[i].bytes>UINTPTR_MAX-p)return bad(e,"Invalid QSA refinement loan extent");
        for(unsigned j=0;j<i;++j) {
            uintptr_t r=(uintptr_t)spans[j].data;
            if(r&&p<r+spans[j].bytes&&r<p+spans[i].bytes)
                return bad(e,"QSA refinement loans overlap");
        }
    }
    return LIE_OK;
}
