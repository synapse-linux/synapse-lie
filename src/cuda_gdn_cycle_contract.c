/* SPDX-License-Identifier: MIT */
#include "cuda_gdn_cycle_internal.h"
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID;}
static int range(const void *data,size_t bytes,size_t alignment) {
    uintptr_t at=(uintptr_t)data;return at && !(at%alignment) && bytes<=UINTPTR_MAX-at;
}
static int overlaps(const void *a,size_t n,const void *b,size_t m) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<y+m && y<x+n;
}
static uint64_t take(uint64_t *used,uint64_t bytes) {
    uint64_t at=(*used+255u)&~UINT64_C(255);*used=at+bytes;return at;
}
lie_status lie_cuda_gdn_cycle_layout_plan(const lie_pending_rows_options *o,uint32_t nk,uint32_t nv,
                                         lie_cuda_gdn_cycle_layout *out,lie_error *e) {
    if(!range(o,sizeof(*o),_Alignof(lie_pending_rows_options)) ||
       !range(out,sizeof(*out),_Alignof(lie_cuda_gdn_cycle_layout)) || overlaps(o,sizeof(*o),out,sizeof(*out)))
        return bad(e,"Invalid GDN cycle layout destination or options");
    size_t core,binding;lie_status s=lie_pending_rows_plan(o,&core,e);if(s!=LIE_OK)return s;
    s=lie_cuda_gdn_pending_plan(o,nk,nv,&binding,e);if(s!=LIE_OK)return s;
    lie_cuda_gdn_cycle_layout p={0};uint64_t rows=o->max_rows,layers=o->layers,n=o->max_streams,used=0;
    p.key_bytes=rows*nk*128u*4u;p.value_bytes=rows*nv*128u*2u;p.gate_bytes=rows*nv*4u;
    p.projection_bytes=rows*((2u*nk+2u*nv)*128u+2u*nv)*2u;
    p.i32_bytes=(8u*rows+2u*n+1u+n*rows)*4u;p.i64_bytes=2u*layers*n*8u;
    p.q=take(&used,p.key_bytes);p.k=take(&used,2u*layers*p.key_bytes);
    p.v=take(&used,2u*layers*p.value_bytes);p.g=take(&used,2u*layers*p.gate_bytes);
    p.beta=take(&used,2u*layers*p.gate_bytes);p.projection=take(&used,layers*p.projection_bytes);
    p.y=take(&used,p.value_bytes);p.out=take(&used,p.value_bytes);p.xs=take(&used,rows*nv*16u);
    p.integers=take(&used,p.i32_bytes);p.pointers=take(&used,p.i64_bytes);
    p.commit_counts=take(&used,4u*n);p.sizes.device_bytes=used;
    p.sizes.pinned_bytes=((p.i32_bytes+7u)&~UINT64_C(7))+p.i64_bytes+4u*n+4u;
    p.sizes.metadata_bytes=(uint64_t)core+binding+sizeof(lie_cuda_gdn_cycle);
    if(used>SIZE_MAX || p.sizes.pinned_bytes>SIZE_MAX || p.sizes.metadata_bytes>SIZE_MAX)
        return bad(e,"GDN cycle allocation exceeds host address space");
    *out=p;return LIE_OK;
}
lie_status lie_cuda_gdn_cycle_plan(const lie_pending_rows_options *o,uint32_t nk,uint32_t nv,
                                  lie_cuda_gdn_cycle_sizes *out,lie_error *e) {
    if(!range(o,sizeof(*o),_Alignof(lie_pending_rows_options)) ||
       !range(out,sizeof(*out),_Alignof(lie_cuda_gdn_cycle_sizes)) || overlaps(o,sizeof(*o),out,sizeof(*out)))
        return bad(e,"Invalid GDN cycle plan destination");
    lie_cuda_gdn_cycle_layout p;lie_status s=lie_cuda_gdn_cycle_layout_plan(o,nk,nv,&p,e);
    if(s==LIE_OK)*out=p.sizes;
    return s;
}
void lie_cuda_gdn_cycle_layout_fields(const lie_cuda_gdn_cycle_layout *p,const lie_pending_rows_options *o,
                                      uint64_t *offsets,uint64_t *bytes) {
    const uint64_t at[]={p->q,p->k,p->v,p->g,p->beta,p->projection,p->y,p->out,p->xs,
        p->integers,p->pointers,p->commit_counts};
    const uint64_t extent[]={p->key_bytes,2u*o->layers*p->key_bytes,2u*o->layers*p->value_bytes,
        2u*o->layers*p->gate_bytes,2u*o->layers*p->gate_bytes,o->layers*p->projection_bytes,
        p->value_bytes,p->value_bytes,p->gate_bytes*4u,
        p->i32_bytes,p->i64_bytes,4u*o->max_streams};
    for(unsigned i=0;i<LIE_GDN_CYCLE_FIELD_COUNT;++i) {offsets[i]=at[i];bytes[i]=extent[i];}
}
lie_status lie_cuda_gdn_cycle_fields_plan(const lie_pending_rows_options *o,uint32_t nk,uint32_t nv,
                                         lie_cuda_gdn_cycle_fields_sizes *out,lie_error *e) {
    if(!range(o,sizeof(*o),_Alignof(lie_pending_rows_options)) ||
       !range(out,sizeof(*out),_Alignof(lie_cuda_gdn_cycle_fields_sizes)) || overlaps(o,sizeof(*o),out,sizeof(*out)))
        return bad(e,"Invalid GDN cycle fields plan destination");
    lie_cuda_gdn_cycle_layout p;lie_status s=lie_cuda_gdn_cycle_layout_plan(o,nk,nv,&p,e);
    if(s!=LIE_OK)return s;
    lie_cuda_gdn_cycle_fields_sizes result={0};uint64_t offsets[LIE_GDN_CYCLE_FIELD_COUNT];
    lie_cuda_gdn_cycle_layout_fields(&p,o,offsets,result.bytes);
    for(unsigned i=0;i<LIE_GDN_CYCLE_FIELD_COUNT;++i)result.device_bytes+=result.bytes[i];
    result.pinned_bytes=p.sizes.pinned_bytes;result.metadata_bytes=p.sizes.metadata_bytes;
    *out=result;return LIE_OK;
}
lie_status lie_cuda_gdn_cycle_factories_plan(const lie_pending_rows_options *o,uint32_t nk,uint32_t nv,
                                            lie_cuda_gdn_cycle_fields_sizes *out,lie_error *e) {
    lie_status s=lie_cuda_gdn_cycle_fields_plan(o,nk,nv,out,e);
    if(s==LIE_OK)out->pinned_bytes=4u*(uint64_t)o->max_streams+4u;
    return s;
}
