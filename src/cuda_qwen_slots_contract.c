/* SPDX-License-Identifier: MIT */
/* TensorFold State/MultiDecoder constructor geometry at the recorded pin.
 * Copyright (c) 2026 TensorFold contributors; third_party/TensorFold-LICENSE. */
#include "cuda_qwen_slots_internal.h"
#include <stdio.h>
#include <string.h>
static lie_status bad(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static int add(uint64_t *x,uint64_t y) {if(y>UINT64_MAX-*x)return 0;*x+=y;return 1;}
static int multiply(uint64_t x,uint64_t y,uint64_t *out) {if(y && x>UINT64_MAX/y)return 0;*out=x*y;return 1;}
static int valid(const void *p,uint64_t n,size_t a) {uintptr_t at=(uintptr_t)p;return at && !(at%a) && n<=UINTPTR_MAX-at;}
static int overlap(const void *a,uint64_t n,const void *b,uint64_t m) {uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<y+m && y<x+n;}
static int tensor(lie_cuda_qwen_slot_tensor *t,uint32_t type,uint32_t zero,uint32_t rank,const uint32_t *shape,uint64_t *total) {
    uint64_t bytes=type==LIE_QS_I64?8u:type==LIE_QS_I32 || type==LIE_QS_F32?4u:type==LIE_QS_I8 || type==LIE_QS_U8?1u:2u;
    *t=(lie_cuda_qwen_slot_tensor){.rank=rank,.dtype=type,.zero=zero};
    for(uint32_t i=0;i<rank;++i) {t->shape[i]=shape[i];if(!multiply(bytes,shape[i],&bytes))return 0;}
    t->bytes=bytes;return bytes<=SIZE_MAX && add(total,bytes);
}
static lie_status state_plan(const lie_qwen_mlx_config *c,const lie_cuda_qwen_slots_options *o,uint32_t initial,lie_cuda_qwen_slot_layout *s,lie_error *e) {
    s->rows=o->depth+1;s->initial_capacity=initial;s->has_mtp=c->mtp_layers!=0;
    if(c->ple_count>LIE_QWEN_MLX_PLE_LAYERS || !c->ple_kernel || !c->ngram_size || c->ngram_size>33 ||
       !c->kv_heads || !c->head_dim || c->head_dim%32u || !c->index_dim || !c->index_ratio || !c->hc_streams || !c->hidden)
        return bad(e,LIE_INVALID,"Invalid original State geometry");
    s->history_rows=c->ple_count?c->ngram_size-1:0;
    for(uint32_t li=0;li<c->layers;++li) {
        s->linear_index[li]=s->attention_index[li]=UINT32_MAX;
        if(c->layer_types[li]==LIE_QWEN_LINEAR)s->linear_index[li]=s->linear_layers++;
        else if(c->layer_types[li]==LIE_QWEN_ATTENTION)s->attention_index[li]=s->attention_layers++;
        else return bad(e,LIE_INVALID,"Invalid original State layer kind");
    }
    uint64_t width=((uint64_t)c->key_heads*2u+c->value_heads)*128u,wide=(uint64_t)c->hc_streams*c->hidden;
    uint64_t tail=(uint64_t)(c->ple_kernel-1u)*c->ngram_size;
    if(width>UINT32_MAX || wide>UINT32_MAX || tail>UINT32_MAX)return bad(e,LIE_RESOURCE_LIMIT,"Original State shape exceeds representation");
    uint32_t one[]={1},conv[]={s->linear_layers,c->conv_kernel-1u,(uint32_t)width};
    uint32_t rec[]={2,s->linear_layers,c->value_heads,c->value_dim,c->key_dim};
    uint32_t ple[]={(uint32_t)tail,(uint32_t)wide};
    if(!tensor(&s->pos,LIE_QS_I32,1,1,one,&s->fixed_bytes) || !tensor(&s->rope_delta,LIE_QS_I32,1,1,one,&s->fixed_bytes) ||
       !tensor(&s->conv,LIE_QS_BF16,1,3,conv,&s->fixed_bytes) || !tensor(&s->rec,LIE_QS_F32,1,5,rec,&s->fixed_bytes))
        return bad(e,LIE_RESOURCE_LIMIT,"Original State tensor size overflow");
    for(uint32_t li=0;li<s->linear_layers;++li) {
        uint32_t k[]={s->rows,c->key_heads,128},v[]={s->rows,c->value_heads,128},gb[]={s->rows,c->value_heads};
        if(!tensor(&s->scratch[li][0],LIE_QS_F32,0,3,k,&s->fixed_bytes) || !tensor(&s->scratch[li][1],LIE_QS_BF16,0,3,v,&s->fixed_bytes) ||
           !tensor(&s->scratch[li][2],LIE_QS_F32,0,2,gb,&s->fixed_bytes) || !tensor(&s->scratch[li][3],LIE_QS_F32,0,2,gb,&s->fixed_bytes))
            return bad(e,LIE_RESOURCE_LIMIT,"Original State scratch size overflow");
    }
    if(!tensor(&s->ple_tail,LIE_QS_BF16,1,2,ple,&s->fixed_bytes) || !tensor(&s->mtp_pos,LIE_QS_I32,1,1,one,&s->fixed_bytes))
        return bad(e,LIE_RESOURCE_LIMIT,"Original State tail size overflow");
    uint64_t kv=(uint64_t)c->kv_heads*c->head_dim*(o->kv_bits?1u:2u)/(o->kv_bits==4?2u:1u);
    uint64_t scale=o->kv_bits?(uint64_t)c->kv_heads*(c->head_dim/32u)*2u:2u,index=(uint64_t)c->index_dim*2u;
    if(kv>UINT32_MAX || scale>UINT32_MAX || index>UINT32_MAX)return bad(e,LIE_RESOURCE_LIMIT,"Original State cache row exceeds representation");
    s->cache_planes[0]=(lie_cache_plane){(uint32_t)kv,1,0,0};s->cache_planes[1]=(lie_cache_plane){(uint32_t)kv,1,0,1};
    s->cache_planes[2]=(lie_cache_plane){(uint32_t)scale,o->kv_bits?1:0,0,2};s->cache_planes[3]=(lie_cache_plane){(uint32_t)scale,o->kv_bits?1:0,0,3};
    s->cache_planes[4]=(lie_cache_plane){(uint32_t)index,1,1,0};s->cache_planes[5]=(lie_cache_plane){(uint32_t)index,c->index_ratio,2,0};
    s->base_options=(lie_cache_storage_options){1,sizeof(s->base_options),s->attention_layers,6,o->capacity,s->initial_capacity,8192,UINT64_MAX};
    s->head_options=s->base_options;s->head_options.layers=s->has_mtp;
    lie_cache_storage_options *opts[]={&s->base_options,&s->head_options};lie_cache_storage_plan *plans[]={&s->base_plan,&s->head_plan};
    s->initial_bytes=s->admitted_bytes=s->fixed_bytes;s->metadata_bytes=sizeof(lie_qwen_owned_slot)+sizeof(lie_cuda_qwen_slot_view);
    for(unsigned i=0;i<2;++i)if(opts[i]->layers) {
        lie_status r=lie_cache_storage_layout(opts[i],s->cache_planes,s->initial_capacity,o->capacity,0,plans[i],e);if(r!=LIE_OK)return r;
        if(!add(&s->initial_bytes,plans[i]->current_bytes) || !add(&s->admitted_bytes,plans[i]->admitted_peak_bytes) || !add(&s->metadata_bytes,plans[i]->metadata_bytes))
            return bad(e,LIE_RESOURCE_LIMIT,"Original State cache admission overflow");
        opts[i]->budget_bytes=plans[i]->admitted_peak_bytes;
    }
    uint64_t rows=s->initial_capacity,blocks=(rows+c->index_ratio-1u)/c->index_ratio;
    uint64_t row=2u*kv+(o->kv_bits?2u*scale:0u)+index;
    s->accounted_cache_bytes=(rows*row+blocks*index)*(s->attention_layers+s->has_mtp);
    return LIE_OK;
}
lie_status lie_cuda_qwen_slots_plan(const lie_qwen_mlx_config *c,const lie_cuda_qwen_slots_options *o,lie_cuda_qwen_slots_layout *out,lie_error *e) {
    if(!valid(c,sizeof(*c),_Alignof(lie_qwen_mlx_config)) || !valid(o,sizeof(*o),_Alignof(lie_cuda_qwen_slots_options)) ||
       !valid(out,sizeof(*out),_Alignof(lie_cuda_qwen_slots_layout)) || overlap(c,sizeof(*c),out,sizeof(*out)) || overlap(o,sizeof(*o),out,sizeof(*out)) ||
       o->abi_version!=1 || o->struct_bytes!=sizeof(*o) || !o->slots || o->slots>65535 || o->depth>=65535 ||
       !o->capacity || o->capacity>INT32_MAX || !o->prefill_rows || o->converged>1 || (o->kv_bits!=0 && o->kv_bits!=8 && o->kv_bits!=4) ||
       !c->layers || c->layers>LIE_QWEN_MLX_LAYERS)
        return bad(e,LIE_INVALID,"Invalid original five-slot options");
    lie_cuda_qwen_slots_layout z={.options=*o};
    lie_cuda_qwen_buffers_group_options b={1,sizeof(b),o->slots,o->depth,o->prefill_rows,o->capacity,c->mtp_layers!=0,o->converged,c->vocab,UINT64_MAX,UINT64_MAX,UINT64_MAX};
    lie_status r=lie_cuda_qwen_buffers_group_plan(c,&b,&z.buffers,e);if(r!=LIE_OK)return r;
    lie_cuda_qwen_gdn_options g={1,sizeof(g),o->slots,z.buffers.roles[LIE_QWB_DECODE].options.rows,UINT64_MAX,UINT64_MAX,UINT64_MAX};
    r=lie_cuda_qwen_gdn_plan(c,&g,&z.gdn,e);if(r!=LIE_OK)return r;
    r=state_plan(c,o,o->capacity<256?o->capacity:256,&z.state,e);if(r!=LIE_OK)return r;
    z.initial_device_bytes=z.buffers.device_allocation_bytes;z.admitted_device_bytes=z.buffers.device_allocation_bytes;
    z.pinned_bytes=z.buffers.pinned_bytes;z.metadata_bytes=sizeof(lie_cuda_qwen_slots);
    uint64_t initial,admitted,metadata,integers,pointers,counts;
    if(!multiply(z.state.initial_bytes,o->slots,&initial) || !multiply(z.state.admitted_bytes,o->slots,&admitted) || !multiply(z.state.metadata_bytes,o->slots,&metadata) ||
       !multiply(z.gdn.fields.bytes[LIE_GDN_CYCLE_INTEGERS],2u,&integers) ||
       !multiply(z.gdn.fields.bytes[LIE_GDN_CYCLE_POINTERS],2u,&pointers) ||
       !multiply(z.gdn.fields.bytes[LIE_GDN_CYCLE_COMMIT_COUNTS],2u,&counts) ||
       !add(&z.initial_device_bytes,z.gdn.fixed_device_bytes) || !add(&z.initial_device_bytes,initial) ||
       !add(&z.admitted_device_bytes,z.gdn.fixed_device_bytes) || !add(&z.admitted_device_bytes,z.gdn.transient_y_max_bytes) ||
       !add(&z.admitted_device_bytes,integers) || !add(&z.admitted_device_bytes,pointers) ||
       !add(&z.admitted_device_bytes,counts) || !add(&z.admitted_device_bytes,admitted) ||
       !add(&z.pinned_bytes,z.gdn.pinned_bytes) || !add(&z.metadata_bytes,z.buffers.metadata_bytes) || !add(&z.metadata_bytes,z.gdn.metadata_bytes) || !add(&z.metadata_bytes,metadata))
        return bad(e,LIE_RESOURCE_LIMIT,"Original five-slot admission overflow");
    if(z.initial_device_bytes>SIZE_MAX || z.admitted_device_bytes>SIZE_MAX || z.metadata_bytes>SIZE_MAX || z.pinned_bytes>SIZE_MAX ||
       z.admitted_device_bytes>o->device_budget_bytes || z.pinned_bytes>o->pinned_budget_bytes || z.metadata_bytes>o->metadata_budget_bytes)
        return bad(e,LIE_RESOURCE_LIMIT,"Original five-slot startup exceeds resource budgets");
    *out=z;return LIE_OK;
}
lie_status lie_cuda_qwen_slots_state_plan(const lie_qwen_mlx_config *c,const lie_cuda_qwen_slots_options *o,lie_cuda_qwen_slots_layout *out,lie_error *e) {
    if(!valid(c,sizeof(*c),_Alignof(lie_qwen_mlx_config)) || !valid(o,sizeof(*o),_Alignof(lie_cuda_qwen_slots_options)) ||
       !valid(out,sizeof(*out),_Alignof(lie_cuda_qwen_slots_layout)) || overlap(c,sizeof(*c),out,sizeof(*out)) || overlap(o,sizeof(*o),out,sizeof(*out)) ||
       o->abi_version!=1 || o->struct_bytes!=sizeof(*o) || o->slots!=1 || o->depth>15 || !o->capacity || o->capacity>INT32_MAX ||
       (o->kv_bits && o->kv_bits!=4 && o->kv_bits!=8) || o->converged || c->mtp_layers>1 || c->conv_kernel!=4 ||
       (c->key_heads!=8 && c->key_heads!=16) || c->value_heads!=3*c->key_heads)
        return bad(e,LIE_INVALID,"Invalid original independent serial State admission");
    /* Reuse the complete admitted configuration validator without allocating
     * its temporary planning descriptor or any actual buffer. */
    lie_cuda_qwen_buffers_options validator={1,sizeof(validator),1,o->capacity,0,0,1,c->vocab,UINT64_MAX,UINT64_MAX,UINT64_MAX};
    lie_cuda_qwen_buffers_layout checked;lie_status r=lie_cuda_qwen_buffers_plan(c,&validator,&checked,e);if(r!=LIE_OK)return r;
    lie_cuda_qwen_slots_layout z={.options=*o};
    r=state_plan(c,o,o->capacity,&z.state,e);if(r!=LIE_OK)return r;
    z.initial_device_bytes=z.state.initial_bytes;z.admitted_device_bytes=z.state.admitted_bytes;
    z.metadata_bytes=sizeof(lie_cuda_qwen_slots);
    if(!add(&z.metadata_bytes,z.state.metadata_bytes) || z.initial_device_bytes>SIZE_MAX || z.admitted_device_bytes>SIZE_MAX ||
       z.metadata_bytes>SIZE_MAX || z.admitted_device_bytes>o->device_budget_bytes || z.metadata_bytes>o->metadata_budget_bytes)
        return bad(e,LIE_RESOURCE_LIMIT,"Original independent serial State exceeds resource budgets");
    *out=z;return LIE_OK;
}
