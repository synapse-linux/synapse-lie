/* SPDX-License-Identifier: MIT */
/* Original Scratch geometry: TensorFold gdn_multi.py at recorded official pin.
 * Copyright (c) 2026 TensorFold contributors; third_party/TensorFold-LICENSE. */
#include "cuda_qwen_gdn_internal.h"
#include <stdio.h>
static lie_status bad(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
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
    for(unsigned i=0;i<LIE_GDN_CYCLE_FIELD_COUNT;++i)
        if(i<5)z.fixed_device_bytes+=z.fields.bytes[i];
    z.transient_y_max_bytes=z.fields.bytes[LIE_GDN_CYCLE_Y];z.pinned_bytes=z.fields.pinned_bytes;
    uint64_t largest=z.fields.bytes[LIE_GDN_CYCLE_INTEGERS];
    if(z.fields.bytes[LIE_GDN_CYCLE_POINTERS]>largest)largest=z.fields.bytes[LIE_GDN_CYCLE_POINTERS];
    uint64_t rounded=1;
    while(rounded<largest) {
        if(rounded>UINT64_MAX/2u)return bad(e,LIE_RESOURCE_LIMIT,"Shared GDN pinned rounding overflow");
        rounded*=2u;
    }
    /* Two blocks per exact power-of-two bin, including possible commit bins.
     * All retained physical cache blocks plus private controls are admitted. */
    if(rounded>UINT64_MAX/4u || 4u*rounded-2u>UINT64_MAX-z.pinned_bytes)
        return bad(e,LIE_RESOURCE_LIMIT,"Shared GDN pinned cache budget overflow");
    z.pinned_bytes+=4u*rounded-2u;
    if(z.fields.metadata_bytes>SIZE_MAX-sizeof(lie_cuda_qwen_gdn))return bad(e,LIE_RESOURCE_LIMIT,"Shared GDN metadata exceeds address space");
    z.metadata_bytes=sizeof(lie_cuda_qwen_gdn)+z.fields.metadata_bytes;
    uint64_t tables=z.fields.bytes[LIE_GDN_CYCLE_INTEGERS]+z.fields.bytes[LIE_GDN_CYCLE_POINTERS]+z.fields.bytes[LIE_GDN_CYCLE_COMMIT_COUNTS];
    if(z.fixed_device_bytes>o->device_budget_bytes || tables>o->device_budget_bytes-z.fixed_device_bytes ||
       z.transient_y_max_bytes>o->device_budget_bytes-z.fixed_device_bytes-tables ||
       z.pinned_bytes>o->pinned_budget_bytes || z.metadata_bytes>o->metadata_budget_bytes)
        return bad(e,LIE_RESOURCE_LIMIT,"Original shared GDN exceeds admitted resource budgets");
    *out=z;return LIE_OK;
}
