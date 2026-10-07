/* SPDX-License-Identifier: MIT */
/* Original Engine/twin resource ownership, not a model forward substitute. */
#include "cuda_qwen_serial_resources_internal.h"
#include "cuda_qwen_slots_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static lie_cuda_qwen_serial_resources *primary(lie_cuda_qwen_serial_resources *p) {return p->parent?p->parent:p;}
static lie_status check(lie_cuda_qwen_serial_resources *p,uint32_t failed,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing original serial resource owner");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Original serial resources belong to another thread");
    int device;cudaError_t ce=cudaGetDevice(&device);
    if(ce!=cudaSuccess){p->failed=1;return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(ce));}
    if(device!=p->device)return fail(e,LIE_WRONG_OWNER,"Original serial resources belong to another device");
    lie_cuda_qwen_serial_resources *base=primary(p);
    if(!failed && (p->failed || p->closing || base->failed || base->closing))
        return fail(e,LIE_BACKEND_FAILED,"Original serial resource family is poisoned or closing");
    if(!failed)for(lie_cuda_qwen_serial_resources *q=base->children;q;q=q->next)
        if(q->failed || q->closing)return fail(e,LIE_BACKEND_FAILED,"Original serial family retains an unfinished twin");
    return LIE_OK;
}
static int overlap(const void *a,uint64_t n,const void *b,uint64_t m) {
    if(!n || !m || !a || !b)return 0;
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<n:x-y<m;
}
int lie_qwen_serial_resource_destination(lie_cuda_qwen_serial_resources *p,const void *out,size_t n,size_t alignment) {
    uintptr_t at=(uintptr_t)out;if(!at || at%alignment || n>UINTPTR_MAX-at)return 0;
    lie_cuda_qwen_serial_resources *base=primary(p);
    for(lie_cuda_qwen_serial_resources *q=base;q;q=q==base?base->children:q->next) {
        if(overlap(out,n,q,sizeof(*q)))return 0;
        if(q->state && (overlap(out,n,q->state,sizeof(*q->state)) ||
            overlap(out,n,q->state->states,sizeof(*q->state->states))))return 0;
        const lie_cuda_qwen_slot_view *state=q->state_view.states;
        if(state) {
            if(overlap(out,n,state,sizeof(*state)))return 0;
            if(overlap(out,n,state->cur,(uint64_t)q->layout.state.state.linear_layers*sizeof(uint32_t)) ||
                overlap(out,n,state->history,(uint64_t)q->layout.state.state.history_rows*sizeof(int64_t)))return 0;
            const lie_cuda_span fixed[]={state->pos,state->rope_delta,state->conv,state->rec,state->ple_tail,state->mtp_pos};
            for(unsigned i=0;i<6;++i)if(overlap(out,n,fixed[i].data,fixed[i].bytes) ||
                overlap(out,n,state->head_cache[i].data,state->head_cache[i].bytes))return 0;
            for(uint32_t li=0;li<q->layout.state.state.linear_layers;++li)for(unsigned i=0;i<4;++i)
                if(overlap(out,n,state->scratch[li][i].data,state->scratch[li][i].bytes))return 0;
            for(uint32_t li=0;li<q->layout.state.state.attention_layers;++li)for(unsigned i=0;i<6;++i)
                if(overlap(out,n,state->cache[li][i].data,state->cache[li][i].bytes))return 0;
        }
    }
    for(unsigned role=0;role<LIE_QWB_GROUP_COUNT;++role)if(base->buffer_held[role])
        for(unsigned i=0;i<LIE_QWB_COUNT;++i) {
            lie_cuda_span v=base->buffer_views[role].tensors[i];
            if(overlap(out,n,v.data,base->buffer_views[role].layout->tensors[i].allocation_bytes))return 0;
        }
    return 1;
}
static lie_status state_create(lie_cuda_qwen_serial_resources *p,lie_error *e) {
    TRY(lie_cuda_qwen_slots_state_create(lie_qwen_model_weights_config(lie_cuda_qwen_weights_catalogue(p->weights)),
        &p->layout.state.options,p->memory,&p->state,e));
    TRY(lie_cuda_qwen_slots_hold(p->state,&p->state_view,e));p->state_held=1;
    if(p->state_view.stream!=p->stream)return fail(e,LIE_INVALID,"Original serial State queue differs from shared buffers");
    return LIE_OK;
}
lie_status lie_cuda_qwen_serial_resources_create(lie_cuda_qwen_weights *weights,lie_cuda_memory *memory,
    const lie_cuda_qwen_serial_resource_options *o,lie_cuda_qwen_serial_resources **out,lie_error *e) {
    uintptr_t at=(uintptr_t)out;
    if(!weights || !memory || !out || at%_Alignof(lie_cuda_qwen_serial_resources *) || sizeof(*out)>UINTPTR_MAX-at || *out ||
       overlap(out,sizeof(*out),o,sizeof(*o)))return fail(e,LIE_INVALID,"Invalid original serial resource destination");
    const lie_qwen_model_weights *host=lie_cuda_qwen_weights_catalogue(weights);
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(host);lie_cuda_qwen_serial_resource_layout layout;
    TRY(lie_cuda_qwen_serial_resources_plan(c,o,0,&layout,e));
    int device;cudaError_t ce=cudaGetDevice(&device);if(ce!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(ce));
    lie_cuda_qwen_serial_resources *p=calloc(1,sizeof(*p));if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original serial resource owner");
    p->owner=pthread_self();p->device=device;p->weights=weights;p->memory=memory;p->layout=layout;p->failed=1;*out=p;
    p->reserved_device=layout.device_bytes;p->reserved_pinned=layout.pinned_bytes;p->reserved_metadata=layout.metadata_bytes;
    TRY(lie_cuda_qwen_weights_pin(weights,e));p->weight_pinned=1;
    TRY(lie_cuda_memory_pin(memory,&p->stream,e));p->memory_pinned=1;
    lie_cuda_qwen_buffers_group_options b={1,sizeof(b),1,layout.max_rows-1,o->prefill_rows,o->capacity,c->mtp_layers!=0,0,c->vocab,
        UINT64_MAX,UINT64_MAX,UINT64_MAX};
    TRY(lie_cuda_qwen_buffers_group_create(c,&b,memory,&p->buffers,e));
    for(unsigned role=0;role<LIE_QWB_GROUP_COUNT;++role)if(layout.buffers.present[role]) {
        TRY(lie_cuda_qwen_buffers_group_hold(p->buffers,role,&p->buffer_views[role],e));p->buffer_held[role]=1;
        if(p->buffer_views[role].stream!=p->stream)return fail(e,LIE_INVALID,"Original serial buffer queue mismatch");
    }
    TRY(state_create(p,e));p->failed=0;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_resources_twin(lie_cuda_qwen_serial_resources *p,lie_cuda_qwen_serial_resources **out,lie_error *e) {
    TRY(check(p,0,e));
    if(p->parent || p->active || !lie_qwen_serial_resource_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_resources *)) || *out)
        return fail(e,LIE_INVALID,"Original twin requires an idle primary and external empty destination");
    lie_cuda_qwen_serial_resource_layout layout;
    TRY(lie_cuda_qwen_serial_resources_plan(lie_qwen_model_weights_config(lie_cuda_qwen_weights_catalogue(p->weights)),&p->layout.options,1,&layout,e));
    if(p->child_count==UINT32_MAX || layout.device_bytes>p->layout.options.device_budget_bytes-p->reserved_device ||
       layout.pinned_bytes>p->layout.options.pinned_budget_bytes-p->reserved_pinned ||
       layout.metadata_bytes>p->layout.options.metadata_budget_bytes-p->reserved_metadata)
        return fail(e,LIE_RESOURCE_LIMIT,"Original twin exceeds aggregate serial resource budgets");
    lie_cuda_qwen_serial_resources *q=calloc(1,sizeof(*q));if(!q)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original serial twin owner");
    q->owner=p->owner;q->device=p->device;q->weights=p->weights;q->memory=p->memory;q->stream=p->stream;q->layout=layout;q->failed=1;
    q->parent=p;q->next=p->children;q->attached=1;p->children=q;++p->child_count;*out=q;
    p->reserved_device+=layout.device_bytes;p->reserved_pinned+=layout.pinned_bytes;p->reserved_metadata+=layout.metadata_bytes;
    for(unsigned role=0;role<LIE_QWB_GROUP_COUNT;++role)if(role!=LIE_QWB_DRAFT) {
        TRY(lie_cuda_qwen_buffers_group_hold(p->buffers,role,&q->buffer_views[role],e));q->buffer_held[role]=1;
    }
    TRY(state_create(q,e));q->failed=0;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_resources_borrow(lie_cuda_qwen_serial_resources *p,lie_cuda_qwen_serial_resource_view *out,
    lie_cuda_qwen_serial_resource_ticket *ticket,lie_error *e) {
    TRY(check(p,0,e));lie_cuda_qwen_serial_resources *base=primary(p);
    if(base->active || !lie_qwen_serial_resource_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_resource_view)) ||
       !lie_qwen_serial_resource_destination(p,ticket,sizeof(*ticket),_Alignof(lie_cuda_qwen_serial_resource_ticket)) || overlap(out,sizeof(*out),ticket,sizeof(*ticket)))
        return fail(e,LIE_INVALID,"Original serial scratch is borrowed or output loans overlap");
    if(p->generation==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original serial resource generation exhausted");
    lie_cuda_qwen_serial_resource_view v={.layout=&p->layout,.weights=p->weights,.state_owner=p->state,
        .state=p->state_view.states,.stream=p->stream};
    for(unsigned role=0;role<LIE_QWB_GROUP_COUNT;++role)v.buffers[role]=p->buffer_views[role];
    memset(p->chain_rows,0,sizeof(p->chain_rows));
    base->active=p;++p->generation;*out=v;*ticket=(lie_cuda_qwen_serial_resource_ticket){p,p->generation};return LIE_OK;
}
lie_status lie_qwen_serial_resource_active(lie_cuda_qwen_serial_resources *p,lie_cuda_qwen_serial_resource_ticket ticket,lie_error *e) {
    TRY(check(p,0,e));
    if(primary(p)->active!=p || ticket.owner!=p || !ticket.generation || ticket.generation!=p->generation)
        return fail(e,LIE_INVALID,"Original serial primitive requires its current shared scratch ticket");
    return LIE_OK;
}
lie_status lie_cuda_qwen_serial_resources_retire(lie_cuda_qwen_serial_resources *p,lie_cuda_qwen_serial_resource_ticket ticket,lie_error *e) {
    TRY(check(p,1,e));lie_cuda_qwen_serial_resources *base=primary(p);
    if(ticket.owner!=p || !ticket.generation || ticket.generation!=p->generation || base->active!=p)
        return fail(e,LIE_INVALID,"Original serial resource ticket is stale or not borrowed");
    base->active=NULL;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_resources_snapshot(lie_cuda_qwen_serial_resources *p,lie_cuda_qwen_serial_resource_status *out,lie_error *e) {
    TRY(check(p,1,e));
    if(!lie_qwen_serial_resource_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_resource_status)))return fail(e,LIE_INVALID,"Invalid original serial resource snapshot destination");
    lie_cuda_qwen_serial_resources *base=primary(p);
    *out=(lie_cuda_qwen_serial_resource_status){p->layout.twin,base->child_count,base->active==p,p->failed,p->closing,p->generation,
        p->layout.device_bytes,p->layout.pinned_bytes,p->layout.metadata_bytes,base->reserved_device,base->reserved_pinned,base->reserved_metadata,
        p->chain_submissions,p->replay_submissions};
    return LIE_OK;
}
lie_status lie_cuda_qwen_serial_resources_close(lie_cuda_qwen_serial_resources **handle,lie_error *e) {
    if(!handle)return fail(e,LIE_INVALID,"Missing original serial resource handle");
    lie_cuda_qwen_serial_resources *p=*handle;if(!p)return LIE_OK;TRY(check(p,1,e));
    lie_cuda_qwen_serial_resources *base=primary(p);
    if(base->active || p->child_count || !lie_qwen_serial_resource_destination(p,handle,sizeof(*handle),_Alignof(lie_cuda_qwen_serial_resources *)))
        return fail(e,LIE_INVALID,"Original serial resources retain shared scratch or twins");
    p->closing=1;
    if(p->state_held){TRY(lie_cuda_qwen_slots_release(p->state,e));p->state_held=0;}
    TRY(lie_cuda_qwen_slots_close(&p->state,e));
    p->state_view=(lie_cuda_qwen_slots_view){0};
    lie_cuda_qwen_buffers_group *buffers=p->parent?p->parent->buffers:p->buffers;
    for(unsigned role=0;role<LIE_QWB_GROUP_COUNT;++role)if(p->buffer_held[role]) {
        TRY(lie_cuda_qwen_buffers_group_release(buffers,role,e));p->buffer_held[role]=0;
    }
    if(!p->parent)TRY(lie_cuda_qwen_buffers_group_close(&p->buffers,e));
    if(p->memory_pinned){TRY(lie_cuda_memory_unpin(p->memory,e));p->memory_pinned=0;}
    if(p->weight_pinned){TRY(lie_cuda_qwen_weights_unpin(p->weights,e));p->weight_pinned=0;}
    if(p->attached) {
        lie_cuda_qwen_serial_resources **at=&base->children;
        while(*at && *at!=p)at=&(*at)->next;
        if(!*at)return fail(e,LIE_BACKEND_FAILED,"Original twin ownership link is missing");
        *at=p->next;--base->child_count;
        base->reserved_device-=p->layout.device_bytes;base->reserved_pinned-=p->layout.pinned_bytes;base->reserved_metadata-=p->layout.metadata_bytes;
    }
    free(p);*handle=NULL;return LIE_OK;
}
