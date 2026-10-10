/* SPDX-License-Identifier: MIT */
#include "cuda_attn_internal.h"
#include "cuda_attn_multi_internal.h"
#include <stdio.h>

static lie_status bad(lie_error *e,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
void lie_cuda_attn_block_multi_build(const lie_cuda_attn_block_args *a,const lie_cuda_attn_multi_binding *b,lie_cuda_attn_multi_args *m) {
    *m=(lie_cuda_attn_multi_args){.abi_version=LIE_CUDA_ATTN_MULTI_ABI,.struct_bytes=sizeof(*m),
        .layer=b->layer,.tables=b->tables,.device_ints=b->device_ints,.device_pointers=b->device_pointers,
        .positions=b->positions,.prep=a->prep,.index=a->index,.selection=a->selection,.attention=a->attention};
    /* Actual first/end come from the immutable table. The common descriptors
     * validate capacity/stride for every stream, including a later longer one. */
    m->prep.context=m->index.context=m->selection.context=m->attention.context=m->prep.capacity;
}
lie_status lie_cuda_attn_block_multi_validate(const lie_cuda_attn_block_args *a,const lie_cuda_attn_multi_binding *b,
    lie_cuda_span guard,lie_error *e) {
    if(!guard.data && guard.bytes)return bad(e,"Invalid empty multi attention guard");
    lie_status st=guard.data?lie_cuda_attn_block_guard_validate(a,guard,e):lie_cuda_attn_block_validate(a,e);
    if(st!=LIE_OK)return st;
    if(!b || (uintptr_t)b%_Alignof(lie_cuda_attn_multi_binding) || b->abi_version!=LIE_CUDA_ATTN_MULTI_BINDING_ABI ||
       b->struct_bytes!=sizeof(*b))return bad(e,"Invalid multi attention owner binding");
    if(a->input.mode || a->tile_rows || a->tile_control.data || a->tile_control.bytes)
        return bad(e,"Multi attention composition requires decode and full-row scratch");
    lie_cuda_attn_multi_args m;lie_cuda_attn_block_multi_build(a,b,&m);
    st=guard.data?lie_cuda_attn_multi_guard_validate(&m,guard,e):lie_cuda_attn_multi_validate(&m,e);
    if(st!=LIE_OK)return st;
    lie_cuda_span all[46],outer[15];uint64_t bytes[46],used[15];lie_cuda_attn_block_spans(a,all,bytes);
    for(unsigned i=0;i<14;++i) { outer[i]=all[i+32];used[i]=bytes[i+32]; }
    outer[14]=guard;used[14]=guard.data?4:0;
    return lie_cuda_attn_multi_outer_validate(&m,(lie_cuda_span){(void*)b,sizeof(*b)},outer,used,15,e);
}
