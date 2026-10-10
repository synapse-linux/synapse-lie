/* SPDX-License-Identifier: MIT */
/* Shape policy follows the audited MiaAI QSA patch; byte ownership is LIE's.
 * Copyright (c) 2026 MiaAI-Lab; see third_party/MiaAI-TensorFold-LICENSE. */
#include "lie/cuda_qsa.h"
#include "lie/cuda_cache_extent.h"
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) { if (e) snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID; }
lie_status lie_cuda_qsa_select_layout(const lie_cuda_qsa_select_args *a,lie_cuda_qsa_select_sizes *s,lie_error *e) {
    if (!a || !s || a->abi_version!=LIE_CUDA_QSA_ABI || a->struct_bytes!=sizeof(*a) ||
        !a->rows || a->rows>65535 || !a->capacity || a->capacity>LIE_CUDA_CACHE_PHYSICAL_MAX || a->context<a->rows || a->context>a->capacity ||
        !a->ratio || a->ratio>32 || !a->budget || a->budget>65536 || a->budget%a->ratio)
        return bad(e,"Invalid QSA selection ABI, context or geometry");
    uint32_t blocks=(a->capacity+a->ratio-1)/a->ratio,launch=(a->context+a->ratio-1)/a->ratio,idw=a->budget+a->ratio;
    *s=(lie_cuda_qsa_select_sizes){.blocks=blocks,.launch_blocks=launch,.id_width=idw,.top=a->budget/a->ratio,.tiled=launch>32768,
        .position=4,.scores=(uint64_t)a->rows*blocks*4,.ids=(uint64_t)a->rows*idw*4,.counts=(uint64_t)a->rows*4,.sparse=(uint64_t)a->rows*4,.status=(uint64_t)a->rows*4};
    return LIE_OK;
}
lie_status lie_cuda_qsa_select_validate(const lie_cuda_qsa_select_args *a,lie_cuda_qsa_select_sizes *s,lie_error *e) {
    lie_status status=lie_cuda_qsa_select_layout(a,s,e);if (status!=LIE_OK) return status;
    if (!a->stream) return bad(e,"Missing QSA selection stream");
    const lie_cuda_span spans[]={a->position,a->scores,a->ids,a->counts,a->sparse,a->status};
    const uint64_t bytes[]={s->position,s->scores,s->ids,s->counts,s->sparse,s->status};
    for (unsigned i=0;i<6;++i) {
        uintptr_t p=(uintptr_t)spans[i].data;
        if (!p || p%4 || bytes[i]>spans[i].bytes || bytes[i]>SIZE_MAX || bytes[i]>UINTPTR_MAX-p) return bad(e,"Invalid QSA selection span");
        for (unsigned j=0;j<i;++j) { uintptr_t q=(uintptr_t)spans[j].data;if (p<q+bytes[j] && q<p+bytes[i]) return bad(e,"QSA selection spans overlap"); }
    }
    return LIE_OK;
}

lie_status lie_cuda_qsa_select_guard_validate(const lie_cuda_qsa_select_args *a,lie_cuda_span global,lie_cuda_span row,lie_error *e) {
    lie_cuda_qsa_select_sizes s;lie_status st=lie_cuda_qsa_select_validate(a,&s,e);if (st!=LIE_OK) return st;
    const lie_cuda_span spans[]={a->position,a->scores,a->ids,a->counts,a->sparse,a->status,global,row};
    const uint64_t bytes[]={s.position,s.scores,s.ids,s.counts,s.sparse,s.status,4,s.status};
    for (unsigned i=6;i<8;++i) {
        uintptr_t p=(uintptr_t)spans[i].data;
        if (!p || p%4 || bytes[i]>spans[i].bytes || bytes[i]>UINTPTR_MAX-p) return bad(e,"Invalid QSA upstream status span");
        for (unsigned j=0;j<i;++j) { uintptr_t q=(uintptr_t)spans[j].data;if (p<q+bytes[j] && q<p+bytes[i]) return bad(e,"QSA upstream status spans overlap"); }
    }
    return LIE_OK;
}
