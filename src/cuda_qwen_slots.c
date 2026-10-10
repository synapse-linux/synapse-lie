/* SPDX-License-Identifier: MIT */
/* Original physical State/five-slot startup; no numerical CPU model forward. */
#include "cuda_qwen_slots_internal.h"
#include "cuda_qwen_gdn_internal.h"
#include "cuda_gdn_cycle_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static lie_status result(lie_cuda_qwen_slots *p,cudaError_t ce,lie_error *e) {
    if(ce==cudaSuccess)return LIE_OK;
    p->failed=1;return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(ce));
}
static lie_status check(lie_cuda_qwen_slots *p,uint32_t failed,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing original five-slot owner");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Original slots belong to another thread");
    int device;lie_status r=result(p,cudaGetDevice(&device),e);if(r!=LIE_OK)return r;
    if(device!=p->device)return fail(e,LIE_WRONG_OWNER,"Original slots belong to another device");
    if(!failed && (p->failed || p->closing))return fail(e,LIE_BACKEND_FAILED,"Original slots are poisoned or closing");
    return LIE_OK;
}
static int intersects(const void *data,uint64_t bytes,const void *other,uint64_t n) {
    uintptr_t a=(uintptr_t)data,b=(uintptr_t)other;
    return n && b && (n>UINTPTR_MAX-b || (a<b+n && b<a+bytes));
}
static int destination(lie_cuda_qwen_slots *p,const void *data,uint64_t bytes,size_t align) {
    uintptr_t at=(uintptr_t)data;
    if(!at || at%align || bytes>UINTPTR_MAX-at || intersects(data,bytes,p,sizeof(*p)) ||
       intersects(data,bytes,p->states,(uint64_t)p->layout.options.slots*sizeof(*p->states)) ||
       intersects(data,bytes,p->views,(uint64_t)p->layout.options.slots*sizeof(*p->views)))return 0;
    if(p->views)for(uint32_t i=0;i<p->layout.options.slots;++i) {
        lie_cuda_qwen_slot_view *v=p->views+i;
        lie_cuda_span fixed[]={v->pos,v->rope_delta,v->conv,v->rec,v->ple_tail,v->mtp_pos};
        for(unsigned j=0;j<6;++j)if(intersects(data,bytes,fixed[j].data,fixed[j].bytes) || intersects(data,bytes,v->head_cache[j].data,v->head_cache[j].bytes))return 0;
        for(uint32_t li=0;li<p->layout.state.linear_layers;++li)for(unsigned j=0;j<4;++j)
            if(intersects(data,bytes,v->scratch[li][j].data,v->scratch[li][j].bytes))return 0;
        for(uint32_t li=0;li<p->layout.state.attention_layers;++li)for(unsigned j=0;j<6;++j)
            if(intersects(data,bytes,v->cache[li][j].data,v->cache[li][j].bytes))return 0;
    }
    for(unsigned role=0;role<LIE_QWB_GROUP_COUNT;++role)if(p->buffer_held[role])for(unsigned j=0;j<LIE_QWB_COUNT;++j)
        if(intersects(data,bytes,p->buffer_views[role].tensors[j].data,p->buffer_views[role].layout->tensors[j].allocation_bytes))return 0;
    if(p->gdn_held)for(unsigned j=0;j<LIE_GDN_CYCLE_FIELD_COUNT;++j) {
        lie_cuda_span s=p->gdn_view.fields.buffers[j];if(intersects(data,bytes,s.data,s.bytes))return 0;
    }
    if(p->gdn_held) {
        lie_cuda_gdn_cycle *cycles[]={p->gdn->cycle,p->gdn->secondary_cycle};
        size_t binding=0;lie_cuda_gdn_pending_plan(&p->layout.gdn.core,p->layout.gdn.nk,p->layout.gdn.nv,&binding,NULL);
        for(unsigned ci=0;ci<2;++ci)if(cycles[ci]) {
            lie_cuda_gdn_cycle *cycle=cycles[ci];
            if(intersects(data,bytes,cycle,sizeof(*cycle)) ||
               intersects(data,bytes,cycle->round.host,p->layout.gdn.fields.pinned_bytes) ||
               intersects(data,bytes,cycle->round.binding,binding))return 0;
            for(unsigned j=LIE_GDN_CYCLE_INTEGERS;j<LIE_GDN_CYCLE_FIELD_COUNT;++j) {
                lie_cuda_span s=cycle->round.fields.buffers[j];
                if(intersects(data,bytes,s.data,s.bytes))return 0;
            }
        }
    }
    return 1;
}
static lie_status allocate(void *ctx,uint64_t bytes,void **out,lie_error *e) {
    lie_cuda_qwen_slots *p=ctx;return lie_cuda_memory_allocate(p->memory,bytes,out,e);
}
static lie_status zero(void *ctx,lie_cache_buffer v,lie_error *e) {
    lie_cuda_qwen_slots *p=ctx;return result(p,cudaMemsetAsync(v.data,0,(size_t)v.bytes,p->stream),e);
}
static lie_status copy(void *ctx,lie_cache_buffer to,lie_cache_buffer from,uint64_t bytes,lie_error *e) {
    lie_cuda_qwen_slots *p=ctx;return result(p,cudaMemcpyAsync(to.data,from.data,(size_t)bytes,cudaMemcpyDeviceToDevice,p->stream),e);
}
static lie_status drain(void *ctx,lie_error *e) {
    lie_cuda_qwen_slots *p=ctx;return result(p,cudaStreamSynchronize(p->stream),e);
}
static lie_status retire(void *ctx,lie_cache_buffer v,lie_error *e) {
    lie_cuda_qwen_slots *p=ctx;return lie_cuda_memory_retire(p->memory,v,e);
}
static lie_status create_tensor(lie_cuda_qwen_slots *p,const lie_cuda_qwen_slot_tensor *t,lie_cuda_span *out,lie_error *e) {
    if(!t->bytes)return LIE_OK; /* Original zero-element tensor metadata. */
    void *data=NULL;lie_status r=allocate(p,t->bytes,&data,e);*out=(lie_cuda_span){data,data?t->bytes:0};
    if(r!=LIE_OK)return r;
    return t->zero?zero(p,(lie_cache_buffer){data,t->bytes},e):LIE_OK;
}
static lie_status create_cache(lie_cuda_qwen_slots *p,const lie_cache_storage_options *o,lie_cache_storage **cache,
                             lie_cuda_span (*views)[6],lie_error *e) {
    if(!o->layers)return LIE_OK;
    lie_cache_storage_ordered_ops ops={1,sizeof(ops),allocate,zero,copy,drain,retire};
    lie_status r=lie_cache_storage_create_ordered(o,p->layout.state.cache_planes,&ops,p,cache,e);if(r!=LIE_OK)return r;
    uint32_t done=0;
    while(!done) {r=lie_cache_storage_step(*cache,&done,e);if(r!=LIE_OK)return r;}
    for(uint32_t li=0;li<o->layers;++li)for(unsigned j=0;j<6;++j) {
        lie_cache_buffer v;r=lie_cache_storage_borrow(*cache,li,j,&v,e);if(r!=LIE_OK)return r;
        views[li][j]=(lie_cuda_span){v.data,v.bytes};
    }
    return LIE_OK;
}
static lie_status create_state(lie_cuda_qwen_slots *p,const lie_qwen_mlx_config *c,uint32_t slot,lie_error *e) {
    lie_cuda_qwen_slot_layout *s=&p->layout.state;lie_qwen_owned_slot *st=p->states+slot;lie_cuda_qwen_slot_view *v=p->views+slot;
    const lie_cuda_qwen_slot_tensor *t[]={&s->pos,&s->rope_delta,&s->conv,&s->rec};
    lie_cuda_span *out[]={&v->pos,&v->rope_delta,&v->conv,&v->rec};
    for(unsigned j=0;j<4;++j) {lie_status r=create_tensor(p,t[j],out[j],e);if(r!=LIE_OK)return r;}
    v->cur=st->cur;v->history=s->history_rows?st->history:NULL;
    for(uint32_t li=0;li<s->linear_layers;++li)for(unsigned j=0;j<4;++j) {
        lie_status r=create_tensor(p,&s->scratch[li][j],&v->scratch[li][j],e);if(r!=LIE_OK)return r;
    }
    lie_status r=create_cache(p,&s->base_options,&st->base,v->cache,e);if(r!=LIE_OK)return r;
    r=create_tensor(p,&s->ple_tail,&v->ple_tail,e);if(r!=LIE_OK)return r;
    for(uint32_t j=0;j<s->history_rows;++j)st->history[j]=c->ple_eos;
    r=create_tensor(p,&s->mtp_pos,&v->mtp_pos,e);if(r!=LIE_OK)return r;
    return create_cache(p,&s->head_options,&st->head,&v->head_cache,e);
}
static lie_status create(const lie_qwen_mlx_config *c,const lie_cuda_qwen_slots_options *o,lie_cuda_memory *memory,
                         lie_cuda_qwen_slots **out,uint32_t independent,lie_error *e) {
    uintptr_t at=(uintptr_t)out;
    if(!memory || !out || at%_Alignof(lie_cuda_qwen_slots *) || sizeof(*out)>UINTPTR_MAX-at ||
       intersects(out,sizeof(*out),c,sizeof(*c)) || intersects(out,sizeof(*out),o,sizeof(*o)) || *out)
        return fail(e,LIE_INVALID,"Invalid original slots destination");
    lie_cuda_qwen_slots_layout layout;
    lie_status r=independent?lie_cuda_qwen_slots_state_plan(c,o,&layout,e):lie_cuda_qwen_slots_plan(c,o,&layout,e);if(r!=LIE_OK)return r;
    int device;if(cudaGetDevice(&device)!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,"Cannot determine original slots device");
    lie_cuda_qwen_slots *p=calloc(1,sizeof(*p));if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original slots metadata");
    p->owner=pthread_self();p->device=device;p->memory=memory;p->layout=layout;p->failed=1;*out=p;
    p->states=calloc(o->slots,sizeof(*p->states));if(!p->states)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original State metadata");
    p->views=calloc(o->slots,sizeof(*p->views));if(!p->views)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original State loans");
    r=lie_cuda_memory_pin(memory,&p->stream,e);if(r!=LIE_OK)return r;p->memory_pinned=1;
    if(!independent) {
        lie_cuda_qwen_buffers_group_options b={1,sizeof(b),o->slots,o->depth,o->prefill_rows,o->capacity,c->mtp_layers!=0,o->converged,c->vocab,UINT64_MAX,UINT64_MAX,UINT64_MAX};
        r=lie_cuda_qwen_buffers_group_create(c,&b,memory,&p->buffers,e);if(r!=LIE_OK)return r;
        lie_cuda_qwen_gdn_options g={1,sizeof(g),o->slots,layout.gdn.core.max_rows,UINT64_MAX,UINT64_MAX,UINT64_MAX};
        r=lie_cuda_qwen_gdn_create(c,&g,memory,p->buffers,&p->gdn,e);if(r!=LIE_OK)return r;
    }
    for(unsigned role=0;role<LIE_QWB_GROUP_COUNT;++role)if(layout.buffers.present[role]) {
        r=lie_cuda_qwen_buffers_group_hold(p->buffers,role,&p->buffer_views[role],e);if(r!=LIE_OK)return r;p->buffer_held[role]=1;
        if(p->buffer_views[role].stream!=p->stream)return fail(e,LIE_INVALID,"Original slots buffer queue mismatch");
    }
    if(!independent) {
        r=lie_cuda_qwen_gdn_hold(p->gdn,&p->gdn_view,e);if(r!=LIE_OK)return r;p->gdn_held=1;
        if(p->gdn_view.stream!=p->stream)return fail(e,LIE_INVALID,"Original slots GDN queue mismatch");
    }
    for(uint32_t slot=0;slot<o->slots;++slot) {r=create_state(p,c,slot,e);if(r!=LIE_OK)return r;++p->constructed_slots;}
    p->failed=0;return LIE_OK;
}
lie_status lie_cuda_qwen_slots_create(const lie_qwen_mlx_config *c,const lie_cuda_qwen_slots_options *o,lie_cuda_memory *m,lie_cuda_qwen_slots **out,lie_error *e) {
    return create(c,o,m,out,0,e);
}
lie_status lie_cuda_qwen_slots_state_create(const lie_qwen_mlx_config *c,const lie_cuda_qwen_slots_options *o,lie_cuda_memory *m,lie_cuda_qwen_slots **out,lie_error *e) {
    return create(c,o,m,out,1,e);
}
lie_status lie_cuda_qwen_slots_hold(lie_cuda_qwen_slots *p,lie_cuda_qwen_slots_view *out,lie_error *e) {
    lie_status r=check(p,0,e);if(r!=LIE_OK)return r;
    if(!destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_slots_view)))return fail(e,LIE_INVALID,"Invalid original slots loan output");
    if(p->holds==UINT32_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original slots hold count exhausted");
    *out=(lie_cuda_qwen_slots_view){.layout=&p->layout,.states=p->views,.gdn=p->gdn_view,.stream=p->stream};
    for(unsigned i=0;i<LIE_QWB_GROUP_COUNT;++i)out->buffers[i]=p->buffer_views[i];
    ++p->holds;return LIE_OK;
}
lie_status lie_cuda_qwen_slots_release(lie_cuda_qwen_slots *p,lie_error *e) {
    lie_status r=check(p,1,e);if(r!=LIE_OK)return r;
    if(!p->holds)return fail(e,LIE_INVALID,"Original slots have no group loan");
    --p->holds;return LIE_OK;
}
lie_status lie_cuda_qwen_slots_snapshot(lie_cuda_qwen_slots *p,lie_cuda_qwen_slots_status *out,lie_error *e) {
    lie_status r=check(p,1,e);if(r!=LIE_OK)return r;
    if(!destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_slots_status)))return fail(e,LIE_INVALID,"Invalid original slots status output");
    *out=(lie_cuda_qwen_slots_status){p->holds,p->failed,p->closing,p->constructed_slots};return LIE_OK;
}
static lie_status retire_tensor(lie_cuda_qwen_slots *p,lie_cuda_span *v,lie_error *e) {
    if(!v->data)return LIE_OK;
    lie_status r=retire(p,(lie_cache_buffer){v->data,v->bytes},e);if(r==LIE_OK)*v=(lie_cuda_span){0};return r;
}
lie_status lie_cuda_qwen_slots_close(lie_cuda_qwen_slots **handle,lie_error *e) {
    if(!handle)return fail(e,LIE_INVALID,"Missing original slots handle");
    lie_cuda_qwen_slots *p=*handle;if(!p)return LIE_OK;lie_status r=check(p,1,e);if(r!=LIE_OK)return r;
    if(!destination(p,handle,sizeof(*handle),_Alignof(lie_cuda_qwen_slots *)) || p->holds)
        return fail(e,LIE_INVALID,"Original slots retain consumers or an overlapping handle");
    if(p->gdn && p->gdn->cycle && p->gdn->cycle->round.phase!=LIE_GDN_CYCLE_IDLE && p->gdn->cycle->round.phase!=LIE_GDN_CYCLE_FAILED)
        return fail(e,LIE_INVALID,"Original slots retain an active GDN frontier");
    if(p->gdn && p->gdn->secondary_cycle && p->gdn->secondary_cycle->round.phase!=LIE_GDN_CYCLE_IDLE &&
       p->gdn->secondary_cycle->round.phase!=LIE_GDN_CYCLE_FAILED)
        return fail(e,LIE_INVALID,"Original slots retain a second active GDN frontier");
    /* The core can be begun before the DEVICE cycle; refuse it too. */
    if(p->gdn && p->gdn->core && (!p->gdn->cycle || p->gdn->cycle->round.phase==LIE_GDN_CYCLE_IDLE) &&
       (!p->gdn->secondary_cycle || p->gdn->secondary_cycle->round.phase==LIE_GDN_CYCLE_IDLE)) {
        lie_pending_rows_status st;r=lie_pending_rows_snapshot(p->gdn->core,&st,e);if(r!=LIE_OK)return r;
        if(st.phase!=LIE_PENDING_IDLE && st.phase!=LIE_PENDING_FAILED)return fail(e,LIE_INVALID,"Original slots retain an active pending core");
    }
    p->closing=1;
    if(p->stream && !p->drained) {r=drain(p,e);if(r!=LIE_OK)return r;p->drained=1;}
    if(p->states)for(uint32_t i=p->layout.options.slots;i--;) {
        r=lie_cache_storage_close(&p->states[i].head,e);if(r!=LIE_OK)return r;
        r=lie_cache_storage_close(&p->states[i].base,e);if(r!=LIE_OK)return r;
        if(!p->views)continue;
        lie_cuda_qwen_slot_view *v=p->views+i;
        lie_cuda_span *fixed[]={&v->mtp_pos,&v->ple_tail,&v->rec,&v->conv,&v->rope_delta,&v->pos};
        for(unsigned j=0;j<6;++j) {r=retire_tensor(p,fixed[j],e);if(r!=LIE_OK)return r;}
        for(uint32_t li=p->layout.state.linear_layers;li--;)for(unsigned j=4;j--;) {r=retire_tensor(p,&v->scratch[li][j],e);if(r!=LIE_OK)return r;}
    }
    if(p->gdn_held) {r=lie_cuda_qwen_gdn_release(p->gdn,e);if(r!=LIE_OK)return r;p->gdn_held=0;}
    r=lie_cuda_qwen_gdn_close(&p->gdn,e);if(r!=LIE_OK)return r;
    for(unsigned role=0;role<LIE_QWB_GROUP_COUNT;++role)if(p->buffer_held[role]) {
        r=lie_cuda_qwen_buffers_group_release(p->buffers,role,e);if(r!=LIE_OK)return r;p->buffer_held[role]=0;
    }
    r=lie_cuda_qwen_buffers_group_close(&p->buffers,e);if(r!=LIE_OK)return r;
    if(p->memory_pinned) {r=lie_cuda_memory_unpin(p->memory,e);if(r!=LIE_OK)return r;p->memory_pinned=0;}
    free(p->views);free(p->states);free(p);*handle=NULL;return LIE_OK;
}
