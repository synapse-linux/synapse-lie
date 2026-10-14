/* SPDX-License-Identifier: MIT */
#include "cuda_attn_internal.h"
#include "cuda_attn_multi_internal.h"
#include <stdio.h>

static lie_status bad(lie_error *e,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
static int overlap(lie_cuda_span a,uint64_t n,lie_cuda_span b,uint64_t m) {
    return n && m && (uintptr_t)a.data<(uintptr_t)b.data+m && (uintptr_t)b.data<(uintptr_t)a.data+n;
}
void lie_cuda_attn_block_multi_storage_build(const lie_cuda_attn_block_args *a,const lie_cuda_attn_multi_storage_binding *b,
    lie_cuda_attn_multi_args *m,lie_cuda_attn_multi_storage *s) {
    lie_cuda_attn_block_multi_build(a,b->binding,m);
    *s=(lie_cuda_attn_multi_storage){LIE_CUDA_ATTN_MULTI_STORAGE_ABI,sizeof(*s),m,b->capacities,b->device_capacities};
}
lie_status lie_cuda_attn_block_multi_storage_validate(const lie_cuda_attn_block_args *a,const lie_cuda_attn_multi_storage_binding *b,
    lie_cuda_span guard,lie_error *e) {
    if(!a || (uintptr_t)a%_Alignof(lie_cuda_attn_block_args) || a->abi_version!=LIE_CUDA_ATTN_BLOCK_ABI || a->struct_bytes!=sizeof(*a))
        return bad(e,"Invalid multi storage attention block ABI");
    if(!b || (uintptr_t)b%_Alignof(lie_cuda_attn_multi_storage_binding) || b->abi_version!=LIE_CUDA_ATTN_MULTI_STORAGE_BINDING_ABI || b->struct_bytes!=sizeof(*b))
        return bad(e,"Invalid enclosing multi storage binding ABI");
    const lie_cuda_attn_multi_binding *base=b->binding;
    if(!base || (uintptr_t)base%_Alignof(lie_cuda_attn_multi_binding) || base->abi_version!=LIE_CUDA_ATTN_MULTI_BINDING_ABI || base->struct_bytes!=sizeof(*base))
        return bad(e,"Invalid multi storage base binding ABI");
    uintptr_t x=(uintptr_t)b,y=(uintptr_t)base;
    if(x<y+sizeof(*base) && y<x+sizeof(*b))return bad(e,"Multi storage and base bindings overlap");
    if((!guard.data && guard.bytes) || a->input.mode || a->tile_rows || a->tile_control.data || a->tile_control.bytes)
        return bad(e,"Multi storage composition requires decode and full-row scratch");
    lie_cuda_attn_multi_args m;lie_cuda_attn_multi_storage s;lie_cuda_attn_block_multi_storage_build(a,b,&m,&s);
    lie_status st=guard.data?lie_cuda_attn_multi_storage_guard_validate(&s,guard,e):lie_cuda_attn_multi_storage_validate(&s,e);
    if(st!=LIE_OK)return st;
    st=lie_cuda_attn_block_storage_base_validate(a,guard.data?&guard:NULL,e);if(st!=LIE_OK)return st;
    lie_cuda_span all[46],outer[17];uint64_t bytes[46],used[17];lie_cuda_attn_block_spans(a,all,bytes);
    for(unsigned i=0;i<14;++i) { outer[i]=all[i+32];used[i]=bytes[i+32]; }
    outer[14]=guard;used[14]=guard.data?4:0;
    outer[15]=(lie_cuda_span){(void*)b,sizeof(*b)};used[15]=sizeof(*b);
    outer[16]=(lie_cuda_span){(void*)a,sizeof(*a)};used[16]=sizeof(*a);
    for(unsigned i=15;i<17;++i)for(unsigned j=0;j<i;++j)if(overlap(outer[i],used[i],outer[j],used[j]))
        return bad(e,"Multi storage HOST owner overlaps an enclosing loan");
    return lie_cuda_attn_multi_storage_outer_validate(&s,(lie_cuda_span){(void*)base,sizeof(*base)},outer,used,17,e);
}
