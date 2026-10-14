/* SPDX-License-Identifier: MIT */
/* Independent C17 resource policy against unchanged TensorFold multi.py. */
#include "lie/qwen_request_policy.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct lie_qwen_request_policy {
    pthread_t owner;lie_qwen_request_policy_options options;lie_qwen_request_policy_ops ops;
    void *context;lie_memory_gate *gate;uint64_t bytes;
    lie_qwen_request_slot_status *slot;
    uint32_t *kept,*free,*order,*ended,kept_count,free_count,ended_count,operating;
};
static lie_status fail(lie_error *e,lie_status r,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return r;
}
static lie_status owner(lie_qwen_request_policy *p,uint32_t mutate,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing cache policy");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Cache policy belongs to another thread");
    if(mutate && p->operating)return fail(e,LIE_INVALID,"Cache policy operation is active");
    return LIE_OK;
}
static int busy(const lie_qwen_request_slot_status *s) { return s->phase==LIE_QWEN_REQUEST_SLOT_LIVE || s->phase==LIE_QWEN_REQUEST_SLOT_FILLING; }
lie_status lie_qwen_request_policy_plan(const lie_qwen_request_policy_options *o,uint64_t *out,lie_error *e) {
    if(!o || !out || o->abi_version!=LIE_QWEN_REQUEST_POLICY_ABI || o->struct_bytes!=sizeof(*o) || !o->slots || !o->first || !o->step)
        return fail(e,LIE_INVALID,"Invalid cache policy options");
    uint64_t n=sizeof(lie_qwen_request_policy)+(uint64_t)o->slots*(sizeof(lie_qwen_request_slot_status)+3u*sizeof(uint32_t))+(uint64_t)o->kept*sizeof(uint32_t)+lie_memory_gate_metadata_bytes();
    if(n>SIZE_MAX || n>o->memory_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Cache policy metadata exceeds budget");
    *out=n;return LIE_OK;
}
lie_status lie_qwen_request_policy_create(const lie_qwen_request_policy_options *o,const lie_qwen_request_policy_ops *ops,void *ctx,lie_qwen_request_policy **out,lie_error *e) {
    if(!out || *out || !ops || ops->abi_version!=LIE_QWEN_REQUEST_POLICY_ABI || ops->struct_bytes!=sizeof(*ops) ||
       !ops->observe || !ops->bytes || !ops->resize || !ops->reset || !ops->drop_kept || !ops->ended)
        return fail(e,LIE_INVALID,"Invalid cache policy backend or destination");
    uint64_t bytes;lie_status r=lie_qwen_request_policy_plan(o,&bytes,e);if(r!=LIE_OK)return r;
    lie_qwen_request_policy *p=calloc(1,(size_t)(bytes-lie_memory_gate_metadata_bytes()));if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate cache policy metadata");
    p->owner=pthread_self();p->options=*o;p->ops=*ops;p->context=ctx;p->bytes=bytes;
    p->slot=(lie_qwen_request_slot_status *)(p+1);p->kept=(uint32_t *)(p->slot+o->slots);
    p->free=p->kept+o->kept;p->order=p->free+o->slots;p->ended=p->order+o->slots;
    for(uint32_t i=0;i<o->slots;++i)p->free[i]=i;
    p->free_count=o->slots;
    lie_memory_gate_options g={LIE_MEMORY_GATE_ABI,sizeof(g),o->room_bytes,o->reserve_bytes,ops->live,ctx};
    r=lie_memory_gate_create(&g,&p->gate,e);if(r!=LIE_OK) { free(p);return r; }
    *out=p;return LIE_OK;
}
lie_status lie_qwen_request_policy_snapshot(lie_qwen_request_policy *p,lie_qwen_request_policy_status *out,lie_error *e) {
    lie_status r=owner(p,0,e);if(r!=LIE_OK)return r;if(!out)return fail(e,LIE_INVALID,"Missing cache policy snapshot");
    lie_qwen_request_policy_status v={.slots=p->options.slots,.free_slots=p->free_count,.kept_entries=p->kept_count,.metadata_bytes=p->bytes};
    r=lie_memory_gate_snapshot(p->gate,&v.gate,e);if(r==LIE_OK)*out=v;return r;
}
lie_status lie_qwen_request_policy_slot(lie_qwen_request_policy *p,uint32_t at,lie_qwen_request_slot_status *out,lie_error *e) {
    lie_status r=owner(p,0,e);if(r!=LIE_OK)return r;
    if(!out || at>=p->options.slots)return fail(e,LIE_INVALID,"Invalid cache slot snapshot");
    *out=p->slot[at];return LIE_OK;
}
static void remove_free(lie_qwen_request_policy *p,uint32_t at) {
    for(uint32_t i=0;i<p->free_count;++i)if(p->free[i]==at) {
        memmove(p->free+i,p->free+i+1,(p->free_count-i-1u)*sizeof(uint32_t));--p->free_count;return;
    }
}
static void append_free(lie_qwen_request_policy *p,uint32_t at) {
    for(uint32_t i=0;i<p->free_count;++i)if(p->free[i]==at)return;
    p->free[p->free_count++]=at;p->slot[at].phase=LIE_QWEN_REQUEST_SLOT_FREE;
}
lie_status lie_qwen_request_policy_set_slot(lie_qwen_request_policy *p,uint32_t at,const lie_qwen_request_slot_status *value,lie_error *e) {
    lie_status r=owner(p,1,e);if(r!=LIE_OK)return r;
    if(!value || at>=p->options.slots || (unsigned)value->phase>LIE_QWEN_REQUEST_SLOT_RETIRED || value->done>1 || value->waiting>1)
        return fail(e,LIE_INVALID,"Invalid cache request metadata");
    if(busy(value))for(uint32_t i=0;i<p->options.slots;++i)if(i!=at && busy(p->slot+i) && p->slot[i].stream_id==value->stream_id)
        return fail(e,LIE_INVALID,"Cache stream ID is already attached to another slot");
    lie_qwen_request_slot_status copied=*value;
    if(copied.phase==LIE_QWEN_REQUEST_SLOT_FREE)append_free(p,at);else remove_free(p,at);
    p->slot[at]=copied;return LIE_OK;
}
lie_status lie_qwen_request_policy_set_kept(lie_qwen_request_policy *p,const uint32_t *indices,uint32_t n,lie_error *e) {
    lie_status r=owner(p,1,e);if(r!=LIE_OK)return r;
    if(n>p->options.kept || (n && !indices))return fail(e,LIE_INVALID,"Invalid kept cache references");
    for(uint32_t i=0;i<n;++i)if(indices[i]>=p->options.slots)return fail(e,LIE_INVALID,"Kept cache index is outside this policy");
    if(n)memmove(p->kept,indices,(size_t)n*sizeof(*indices));
    p->kept_count=n;return LIE_OK;
}
lie_status lie_qwen_request_policy_acquire(lie_qwen_request_policy *p,uint32_t *out,lie_error *e) {
    lie_status r=owner(p,1,e);if(r!=LIE_OK)return r;
    if(!out)return fail(e,LIE_INVALID,"Missing free cache slot output");
    if(!p->free_count)return fail(e,LIE_RESOURCE_LIMIT,"No free cache slot");
    uint32_t at=p->free[--p->free_count];p->slot[at]=(lie_qwen_request_slot_status){.phase=LIE_QWEN_REQUEST_SLOT_RESERVED};*out=at;return LIE_OK;
}
static lie_status observe(lie_qwen_request_policy *p,uint32_t at,lie_qwen_request_policy_view *out,lie_error *e) {
    lie_status r=p->ops.observe(p->context,at,out,e);if(r!=LIE_OK)return r;
    uint32_t first=p->options.first<out->limit?p->options.first:out->limit;
    if(!out->limit || out->capacity<first || out->capacity>out->limit || out->position>out->capacity || out->mtp_length>out->capacity)
        return fail(e,LIE_INVALID,"Backend cache view has invalid extents");
    return LIE_OK;
}
static void drop(lie_qwen_request_policy *p,uint32_t at) {
    uint32_t n=0;for(uint32_t i=0;i<p->kept_count;++i)if(p->kept[i]!=at)p->kept[n++]=p->kept[i];
    p->kept_count=n;p->ops.drop_kept(p->context,at);
}
static lie_status shrink(lie_qwen_request_policy *p,uint32_t at,uint32_t force,lie_error *e) {
    lie_status r=p->ops.reset(p->context,at,e);if(r!=LIE_OK)return r;
    lie_qwen_request_policy_view before;r=observe(p,at,&before,e);if(r!=LIE_OK)return r;
    if(!force && before.capacity<=p->options.first)return LIE_OK;
    uint32_t first=p->options.first<before.limit?p->options.first:before.limit;
    r=p->ops.resize(p->context,at,first,e);if(r!=LIE_OK)return r;
    lie_qwen_request_policy_view after;r=observe(p,at,&after,e);if(r!=LIE_OK)return r;
    if(after.accounted_bytes>before.accounted_bytes)return fail(e,LIE_INVALID,"Backend cache shrink increased accounting");
    return lie_memory_gate_give(p->gate,before.accounted_bytes-after.accounted_bytes,e);
}
static lie_status evict(lie_qwen_request_policy *p,uint32_t keep,uint32_t protect,uint32_t *out,lie_error *e) {
    for(uint32_t i=0;i<p->kept_count;++i) {
        uint32_t at=p->kept[i];
        if(at==keep || at==protect || busy(p->slot+at))continue;
        drop(p,at);lie_status r=shrink(p,at,0,e);if(r!=LIE_OK)return r;
        append_free(p,at);*out=1;return LIE_OK;
    }
    *out=0;return LIE_OK;
}
static lie_status grow(lie_qwen_request_policy *p,uint32_t at,uint64_t needed,uint32_t alone,uint32_t protect,uint32_t *out,lie_error *e) {
    lie_qwen_request_policy_view before;lie_status r=observe(p,at,&before,e);if(r!=LIE_OK)return r;
    if(needed<=before.capacity || before.capacity>=before.limit) { *out=1;return LIE_OK; }
    uint64_t rounded=needed>before.limit?before.limit:((needed+p->options.step-1u)/p->options.step)*p->options.step;
    uint32_t size=rounded>before.limit?before.limit:(uint32_t)rounded;
    uint64_t bytes,layer;r=p->ops.bytes(p->context,at,size,&bytes,&layer,e);if(r!=LIE_OK)return r;
    if(bytes<before.accounted_bytes || layer>UINT64_MAX-(bytes-before.accounted_bytes))
        return fail(e,LIE_RESOURCE_LIMIT,"Cache growth admission exceeds accounting range");
    uint64_t extra=bytes-before.accounted_bytes+layer;
    for(;;) {
        uint32_t fits;r=lie_memory_gate_fits(p->gate,extra,&fits,e);if(r!=LIE_OK)return r;if(fits)break;
        uint32_t removed;r=evict(p,at,protect,&removed,e);if(r!=LIE_OK)return r;
        if(!removed) { if(alone)break;*out=0;return LIE_OK; }
    }
    lie_memory_gate_status gate;r=lie_memory_gate_snapshot(p->gate,&gate,e);if(r!=LIE_OK)return r;
    if(bytes-before.accounted_bytes>UINT64_MAX-gate.held_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Cache growth held counter exceeds range");
    r=p->ops.resize(p->context,at,size,e);
    lie_error original=e?*e:(lie_error){0};lie_qwen_request_policy_view after;
    lie_status observed=observe(p,at,&after,e);if(observed!=LIE_OK)return observed;
    if(after.accounted_bytes<before.accounted_bytes)return fail(e,LIE_INVALID,"Backend growth decreased accounting");
    lie_status accounted=lie_memory_gate_take(p->gate,after.accounted_bytes-before.accounted_bytes,e);if(accounted!=LIE_OK)return accounted;
    if(r!=LIE_OK) { if(e)*e=original;return r; }
    if(p->ops.empty) { r=p->ops.empty(p->context,e);if(r!=LIE_OK)return r; }
    *out=1;return LIE_OK;
}
lie_status lie_qwen_request_policy_grow(lie_qwen_request_policy *p,uint32_t at,uint64_t needed,uint32_t alone,uint32_t protect,uint32_t *out,lie_error *e) {
    lie_status r=owner(p,1,e);if(r!=LIE_OK)return r;
    if(at>=p->options.slots || !out || alone>1 || (protect!=UINT32_MAX && protect>=p->options.slots))return fail(e,LIE_INVALID,"Invalid cache growth request");
    p->operating=1;r=grow(p,at,needed,alone,protect,out,e);p->operating=0;return r;
}
lie_status lie_qwen_request_policy_shrink(lie_qwen_request_policy *p,uint32_t at,uint32_t force,lie_error *e) {
    lie_status r=owner(p,1,e);if(r!=LIE_OK)return r;
    if(at>=p->options.slots || force>1 || busy(p->slot+at))return fail(e,LIE_INVALID,"Invalid or busy cache shrink request");
    p->operating=1;r=shrink(p,at,force,e);p->operating=0;return r;
}
lie_status lie_qwen_request_policy_finish(lie_qwen_request_policy *p,uint32_t at,lie_error *e) {
    lie_status r=owner(p,1,e);if(r!=LIE_OK)return r;
    if(at>=p->options.slots)return fail(e,LIE_INVALID,"Invalid cache finish index");
    if(p->slot[at].phase==LIE_QWEN_REQUEST_SLOT_FREE)return LIE_OK;
    p->slot[at].phase=LIE_QWEN_REQUEST_SLOT_RETIRED;
    for(uint32_t i=0;i<p->kept_count;++i)if(p->kept[i]==at)return LIE_OK;
    p->operating=1;r=shrink(p,at,0,e);if(r==LIE_OK)append_free(p,at);p->operating=0;return r;
}
lie_status lie_qwen_request_policy_make_room(lie_qwen_request_policy *p,const uint32_t **out,uint32_t *count,lie_error *e) {
    lie_status r=owner(p,1,e);if(r!=LIE_OK)return r;
    if(!out || !count)return fail(e,LIE_INVALID,"Missing cache room result");
    p->operating=1;p->ended_count=0;
    for(;;) {
        uint32_t n=0;
        for(uint32_t i=0;i<p->options.slots;++i)if(p->slot[i].phase==LIE_QWEN_REQUEST_SLOT_LIVE && !p->slot[i].done) {
            uint32_t j=n;while(j && p->slot[p->order[j-1u]].stream_id>p->slot[i].stream_id) { p->order[j]=p->order[j-1u];--j; }
            p->order[j]=i;++n;
        }
        uint32_t blocked=0;
        for(uint32_t i=0;i<n;++i) {
            uint32_t at=p->order[i];lie_qwen_request_policy_view v;r=observe(p,at,&v,e);if(r!=LIE_OK)goto end;
            uint64_t rows=(v.position>v.mtp_length?v.position:v.mtp_length)+(uint64_t)p->slot[at].drafts+p->options.depth+2u;
            uint32_t accepted;
            if(blocked)p->slot[at].waiting=rows>v.capacity;
            else { r=grow(p,at,rows,n==1,UINT32_MAX,&accepted,e);if(r!=LIE_OK)goto end;p->slot[at].waiting=!accepted; }
            blocked|=p->slot[at].waiting;
        }
        if(n>1 && p->slot[p->order[0]].waiting) {
            uint32_t at=p->order[n-1u];
            r=lie_memory_gate_count(p->gate,0,1,e);if(r!=LIE_OK)goto end;
            p->slot[at].done=1;p->slot[at].waiting=0;p->slot[at].phase=LIE_QWEN_REQUEST_SLOT_RETIRED;
            p->ops.ended(p->context,at,p->slot[at].stream_id);drop(p,at);
            r=shrink(p,at,0,e);if(r!=LIE_OK)goto end;
            append_free(p,at);p->ended[p->ended_count++]=at;continue;
        }
        r=lie_memory_gate_count(p->gate,blocked!=0,0,e);if(r!=LIE_OK)goto end;
        *out=p->ended;*count=p->ended_count;break;
    }
end:
    p->operating=0;return r;
}
lie_status lie_qwen_request_policy_output_limit(uint32_t capacity,uint32_t prompt,uint32_t depth,uint32_t requested,uint32_t *out,lie_error *e) {
    if(!out || prompt>=capacity || (uint64_t)depth+1u>=capacity-prompt)
        return fail(e,LIE_INVALID,"Prompt leaves no output room in the logical context");
    uint32_t room=capacity-prompt-depth-1u;
    *out=!requested?1:requested<room?requested:room;return LIE_OK;
}
lie_status lie_qwen_request_policy_close(lie_qwen_request_policy **handle,lie_error *e) {
    if(!handle)return fail(e,LIE_INVALID,"Missing cache policy handle");
    if(!*handle)return LIE_OK;
    lie_status r=owner(*handle,1,e);if(r!=LIE_OK)return r;
    r=lie_memory_gate_close(&(*handle)->gate,e);if(r!=LIE_OK)return r;
    free(*handle);*handle=NULL;return LIE_OK;
}
