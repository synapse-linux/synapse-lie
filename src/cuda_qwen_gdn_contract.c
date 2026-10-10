/* SPDX-License-Identifier: MIT */
/* Original Scratch geometry: TensorFold gdn_multi.py at recorded official pin.
 * Copyright (c) 2026 TensorFold contributors; third_party/TensorFold-LICENSE. */
#include "cuda_qwen_gdn_internal.h"
#include <stdio.h>
static lie_status bad(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static int add(uint64_t *x,uint64_t y) {if(y>UINT64_MAX-*x)return 0;*x+=y;return 1;}
static int range(const void *p,uint64_t n,size_t align) {uintptr_t at=(uintptr_t)p;return at && !(at%align) && n<=UINTPTR_MAX-at;}
static int overlap(const void *a,uint64_t n,const void *b,uint64_t m) {uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return n && m && x<y+m && y<x+n;}
lie_status lie_cuda_qwen_gdn_plan(const lie_qwen_mlx_config *c,const lie_cuda_qwen_gdn_options *o,lie_cuda_qwen_gdn_sizes *out,lie_error *e) {
    if(!range(c,sizeof(*c),_Alignof(lie_qwen_mlx_config)) || !range(o,sizeof(*o),_Alignof(lie_cuda_qwen_gdn_options)) ||
       !range(out,sizeof(*out),_Alignof(lie_cuda_qwen_gdn_sizes)) || overlap(c,sizeof(*c),out,sizeof(*out)) || overlap(o,sizeof(*o),out,sizeof(*out)) ||
       o->abi_version!=1 || o->struct_bytes!=sizeof(*o) || !c->layers || c->layers>LIE_QWEN_MLX_LAYERS ||
       c->key_dim!=128 || c->value_dim!=128 || c->conv_kernel!=4)
        return bad(e,LIE_INVALID,"Invalid original shared GDN options or model geometry");
    lie_cuda_qwen_gdn_sizes z={.core={o->max_streams,o->max_rows,0,SIZE_MAX},.nk=c->key_heads,.nv=c->value_heads};
    for(uint32_t i=0;i<c->layers;++i) {
        if(c->layer_types[i]==LIE_QWEN_LINEAR)++z.core.layers;
        else if(c->layer_types[i]!=LIE_QWEN_ATTENTION)return bad(e,LIE_INVALID,"Invalid original shared GDN layer kind");
    }
    lie_status r=lie_cuda_gdn_cycle_factories_plan(&z.core,z.nk,z.nv,&z.fields,e);if(r!=LIE_OK)return r;
    for(unsigned i=0;i<5;++i)if(!add(&z.fixed_device_bytes,z.fields.bytes[i]))
        return bad(e,LIE_RESOURCE_LIMIT,"Shared GDN fixed storage overflow");
    z.transient_y_max_bytes=z.fields.bytes[LIE_GDN_CYCLE_Y];
    uint64_t largest=z.fields.bytes[LIE_GDN_CYCLE_INTEGERS];
    if(z.fields.bytes[LIE_GDN_CYCLE_POINTERS]>largest)largest=z.fields.bytes[LIE_GDN_CYCLE_POINTERS];
    if(z.fields.bytes[LIE_GDN_CYCLE_COMMIT_COUNTS]>largest)largest=z.fields.bytes[LIE_GDN_CYCLE_COMMIT_COUNTS];
    uint64_t rounded=1;
    while(rounded<largest) {
        if(rounded>UINT64_MAX/2u)return bad(e,LIE_RESOURCE_LIMIT,"Shared GDN pinned rounding overflow");
        rounded*=2u;
    }
    /* An old commit-count upload can overlap a successor's I32/I64 uploads.
     * Admit three blocks per exact-size bin and two private cycle controls. */
    if(rounded>UINT64_MAX/6u || z.fields.pinned_bytes>UINT64_MAX/2u ||
       6u*rounded-3u>UINT64_MAX-2u*z.fields.pinned_bytes)
        return bad(e,LIE_RESOURCE_LIMIT,"Shared GDN pinned cache budget overflow");
    z.pinned_bytes=2u*z.fields.pinned_bytes+6u*rounded-3u;
    size_t core_bytes=0;r=lie_pending_rows_plan(&z.core,&core_bytes,e);if(r!=LIE_OK)return r;
    z.metadata_bytes=sizeof(lie_cuda_qwen_gdn);
    if(z.fields.metadata_bytes<core_bytes || !add(&z.metadata_bytes,z.fields.metadata_bytes) ||
       !add(&z.metadata_bytes,z.fields.metadata_bytes-core_bytes))
        return bad(e,LIE_RESOURCE_LIMIT,"Shared GDN metadata exceeds address space");
    uint64_t tables=0;
    if(!add(&tables,z.fields.bytes[LIE_GDN_CYCLE_INTEGERS]) ||
       !add(&tables,z.fields.bytes[LIE_GDN_CYCLE_POINTERS]) ||
       !add(&tables,z.fields.bytes[LIE_GDN_CYCLE_COMMIT_COUNTS]))
        return bad(e,LIE_RESOURCE_LIMIT,"Shared GDN table storage overflow");
    if(z.metadata_bytes>SIZE_MAX || z.fixed_device_bytes>o->device_budget_bytes ||
       tables>(o->device_budget_bytes-z.fixed_device_bytes)/2u ||
       z.transient_y_max_bytes>o->device_budget_bytes-z.fixed_device_bytes-2u*tables ||
       z.pinned_bytes>o->pinned_budget_bytes || z.metadata_bytes>o->metadata_budget_bytes)
        return bad(e,LIE_RESOURCE_LIMIT,"Original shared GDN exceeds admitted resource budgets");
    *out=z;return LIE_OK;
}
