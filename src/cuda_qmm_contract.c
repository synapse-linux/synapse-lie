/* SPDX-License-Identifier: MIT */
/* Split-K/row-tile policy follows TensorFold qmm.py (MIT), see provenance. */
/* Copyright (c) 2026 TensorFold contributors. See third_party/TensorFold-LICENSE. */
#include "lie/cuda_qmm.h"
#include <limits.h>
#include <stdio.h>

static lie_status invalid(lie_error *e, const char *message) {
    if (e) snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
lie_status lie_cuda_qmm_plan(const lie_cuda_qmm_args *a, lie_cuda_qmm_sizes *out, lie_error *e) {
    if (!a || !out || a->abi_version!=LIE_CUDA_QMM_ABI || a->struct_bytes!=sizeof(*a) ||
        !a->m || !a->n || !a->k || a->m>INT_MAX-127u || a->n>INT_MAX-127u || a->k>INT_MAX ||
        a->input_stride<a->k || a->input_stride>INT_MAX || a->input_stride%8 || a->k%32 ||
        a->mode>LIE_CUDA_QMM_PREFILL || a->output_f32>1 || a->tile>=LIE_CUDA_QMM_PREFILL_TILE_COUNT ||
        (!a->mode && (a->tile || a->m>65535)))
        return invalid(e,"Invalid CUDA affine32 ABI, dimensions, stride or mode");
    uint32_t npad=((a->n+127)/128)*128, groups=a->k/32, sk=1, columns=(a->n+63)/64;
    /* Family qmm.py target160/sk32. Cluster shapes use at most8 blocks;
     * larger ordinary shapes borrow a partial buffer and reduce in order.
     * HC down instead consumes its explicit32 slices in the fused writeback.
     * The output projection overrides the generic target160 choice of4. */
    while (sk<32 && (uint64_t)columns*sk<160 && groups%(2*sk)==0 && groups/(2*sk)>=8) sk*=2;
    if (a->n==2560 && a->k==6144) sk=8;
    uint32_t tile=a->m<=16?16:a->m<=32?32:64;
    if ((uint64_t)((a->m+tile-1)/tile)*columns>INT_MAX)
        return invalid(e,"CUDA affine32 grid exceeds kernel index range");
    *out=(lie_cuda_qmm_sizes){npad,a->mode?1:sk,tile,
        ((uint64_t)(a->m-1)*a->input_stride+a->k)*2,
        (uint64_t)npad*(a->k/2),(uint64_t)npad*groups*2,
        a->mode?0:(uint64_t)a->m*groups*4,(uint64_t)a->m*a->n*(a->output_f32?4:2),
        a->mode || sk<=8?0:(uint64_t)a->m*a->n*sk*4};
    return LIE_OK;
}
static int span(lie_cuda_span s, uint64_t size, unsigned alignment) {
    uintptr_t p=(uintptr_t)s.data;
    return p && p%alignment==0 && size<=s.bytes && size<=SIZE_MAX && size<=UINTPTR_MAX-p;
}
static int overlap(lie_cuda_span a, uint64_t na, lie_cuda_span b, uint64_t nb) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return na && nb && x<y+nb && y<x+na;
}
static lie_status validate_spans(const lie_cuda_qmm_args *a,const lie_cuda_qmm_sizes *out,lie_error *e) {
    if (!a->stream || !span(a->x,out->input_bytes,16) || !span(a->words,out->words_bytes,16) ||
        !span(a->scales,out->parameter_bytes,16) || !span(a->biases,out->parameter_bytes,16) ||
        !span(a->output,out->output_bytes,a->output_f32?4:2) ||
        (out->partials_bytes && !span(a->partials,out->partials_bytes,4)) ||
        (out->sums_bytes && !span(a->sums,out->sums_bytes,4)))
        return invalid(e,"Invalid CUDA affine32 buffer capacity, alignment or stream");
    lie_cuda_span inputs[]={a->x,a->words,a->scales,a->biases};
    uint64_t lengths[]={out->input_bytes,out->words_bytes,out->parameter_bytes,out->parameter_bytes};
    for (unsigned i=0;i<4;++i) {
        if (overlap(a->output,out->output_bytes,inputs[i],lengths[i]) ||
            (out->sums_bytes && overlap(a->sums,out->sums_bytes,inputs[i],lengths[i])) ||
            (out->partials_bytes && overlap(a->partials,out->partials_bytes,inputs[i],lengths[i])))
            return invalid(e,"CUDA affine32 outputs overlap inputs");
    }
    if (out->sums_bytes && overlap(a->sums,out->sums_bytes,a->output,out->output_bytes))
        return invalid(e,"CUDA affine32 scratch overlaps output");
    if (out->partials_bytes &&
        (overlap(a->partials,out->partials_bytes,a->output,out->output_bytes) ||
         overlap(a->partials,out->partials_bytes,a->sums,out->sums_bytes)))
        return invalid(e,"CUDA affine32 partials overlap output or sums");
    return LIE_OK;
}
lie_status lie_cuda_qmm_validate(const lie_cuda_qmm_args *a,lie_cuda_qmm_sizes *out,lie_error *e) {
    lie_status s=lie_cuda_qmm_plan(a,out,e);return s==LIE_OK?validate_spans(a,out,e):s;
}
static lie_status guard_spans(const lie_cuda_qmm_args *a,const lie_cuda_qmm_sizes *s,lie_cuda_span guard,lie_error *e) {
    if (!span(guard,4,4)) return invalid(e,"Invalid CUDA affine32 upstream status");
    const lie_cuda_span p[]={a->x,a->words,a->scales,a->biases,a->sums,a->output,a->partials};
    const uint64_t n[]={s->input_bytes,s->words_bytes,s->parameter_bytes,s->parameter_bytes,s->sums_bytes,s->output_bytes,s->partials_bytes};
    for (unsigned i=0;i<7;++i) if (overlap(guard,4,p[i],n[i])) return invalid(e,"CUDA affine32 upstream status overlaps operands");
    return LIE_OK;
}
lie_status lie_cuda_qmm_guard_validate(const lie_cuda_qmm_args *a,lie_cuda_span guard,lie_error *e) {
    lie_cuda_qmm_sizes s;lie_status r=lie_cuda_qmm_validate(a,&s,e);return r==LIE_OK?guard_spans(a,&s,guard,e):r;
}
lie_status lie_cuda_qmm_partials_validate(const lie_cuda_qmm_args *a,uint32_t parts,lie_cuda_qmm_sizes *out,lie_error *e) {
    lie_status s=lie_cuda_qmm_plan(a,out,e);if (s!=LIE_OK) return s;
    if (a->mode || !a->output_f32 || !parts || parts>32 || (parts&(parts-1)) || (a->k/32)%parts)
        return invalid(e,"Invalid CUDA affine32 partial-slice request");
    /* Decode m<=65535 and n<=INT_MAX-127 bound the product below UINT64_MAX. */
    out->split_k=parts;out->output_bytes*=parts;out->partials_bytes=0;
    return validate_spans(a,out,e);
}
lie_status lie_cuda_qmm_partials_guard_validate(const lie_cuda_qmm_args *a,uint32_t parts,lie_cuda_span guard,lie_error *e) {
    lie_cuda_qmm_sizes s;lie_status r=lie_cuda_qmm_partials_validate(a,parts,&s,e);return r==LIE_OK?guard_spans(a,&s,guard,e):r;
}
