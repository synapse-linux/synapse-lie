/* SPDX-License-Identifier: MIT */
/* Independently specified C17 replay ownership preserving original
 * TensorFold prefix/parity semantics. No model arithmetic. */
#include "lie/pending_rows.h"
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint64_t id; uint32_t base,count,saved_count;uint64_t saved_serial; } stream_entry;
struct lie_pending_rows {
    pthread_t owner;
    lie_pending_rows_options options;
    lie_pending_rows_status status;
    uint32_t outcome, preceding_rows;uint64_t replay_serial,queued_generation;
    stream_entry *registered;
    lie_pending_rows_segment *active;
    int32_t *prepared;
};
_Static_assert(sizeof(lie_pending_rows)%_Alignof(stream_entry)==0,
               "Pending-row registrations must be aligned");
_Static_assert(sizeof(lie_pending_rows)%_Alignof(lie_pending_rows_segment)==0 &&
               sizeof(stream_entry)%_Alignof(lie_pending_rows_segment)==0,
               "Pending-row segments must be aligned");
static lie_status fail(lie_error *e, lie_status s, const char *m) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", m);
    return s;
}
static lie_status check(lie_pending_rows *p, int failed, lie_error *e) {
    if (!p) return fail(e,LIE_INVALID,"Missing pending-row owner");
    if (!pthread_equal(p->owner,pthread_self())) return fail(e,LIE_WRONG_OWNER,"Pending rows belong to another thread");
    if (!failed && p->status.phase==LIE_PENDING_FAILED)
        return fail(e,LIE_BACKEND_FAILED,"Pending-row owner is poisoned");
    return LIE_OK;
}
static int ticket(lie_pending_rows *p, lie_pending_rows_ticket t) {
    return t.owner==p && t.generation && t.generation==p->status.generation;
}
static int range(const void *data, size_t bytes, size_t alignment) {
    uintptr_t at=(uintptr_t)data;
    return at && !(at%alignment) && bytes<=UINTPTR_MAX-at;
}
static int overlaps(const void *a, size_t n, const void *b, size_t m) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    return n && m && x<y+m && y<x+n;
}
static int touches(lie_pending_rows *p, const void *data, size_t bytes) {
    return overlaps(p,p->status.storage_bytes,data,bytes);
}
static uint32_t find(lie_pending_rows *p, uint64_t id) {
    for (uint32_t i=0;i<p->options.max_streams;++i) if(p->registered[i].id==id) return i;
    return p->options.max_streams;
}
lie_status lie_pending_rows_plan(const lie_pending_rows_options *o, size_t *out, lie_error *e) {
    if (!o || !out || !o->max_streams || o->max_streams>65535u || !o->max_rows ||
        o->max_rows>INT32_MAX || !o->layers || o->layers>65535u)
        return fail(e,LIE_INVALID,"Invalid pending-row capacity or layer count");
    size_t one=sizeof(stream_entry)+sizeof(lie_pending_rows_segment)+sizeof(int32_t);
    if (o->max_streams>(SIZE_MAX-sizeof(lie_pending_rows))/one ||
        !range(out,sizeof(*out),_Alignof(size_t)) || overlaps(o,sizeof(*o),out,sizeof(*out)))
        return fail(e,LIE_INVALID,"Invalid pending-row storage calculation");
    *out=sizeof(lie_pending_rows)+(size_t)o->max_streams*one;
    return LIE_OK;
}
lie_status lie_pending_rows_create(const lie_pending_rows_options *o, lie_pending_rows **out, lie_error *e) {
    if (!range(out,sizeof(*out),_Alignof(lie_pending_rows *)) || *out ||
        (o && overlaps(o,sizeof(*o),out,sizeof(*out))))
        return fail(e,LIE_INVALID,"Invalid pending-row destination");
    size_t bytes;lie_status s=lie_pending_rows_plan(o,&bytes,e);if(s!=LIE_OK)return s;
    if (bytes>o->memory_budget_bytes) return fail(e,LIE_RESOURCE_LIMIT,"Pending rows exceed metadata budget");
    lie_pending_rows *p=calloc(1,bytes);if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate pending-row metadata");
    p->owner=pthread_self();p->options=*o;
    p->status.phase=LIE_PENDING_IDLE;p->status.storage_bytes=bytes;
    p->registered=(stream_entry *)(p+1);
    p->active=(lie_pending_rows_segment *)(p->registered+o->max_streams);
    p->prepared=(int32_t *)(p->active+o->max_streams);
    *out=p;return LIE_OK;
}
lie_status lie_pending_rows_snapshot(lie_pending_rows *p, lie_pending_rows_status *out, lie_error *e) {
    lie_status s=check(p,1,e);if(s!=LIE_OK)return s;
    if(!range(out,sizeof(*out),_Alignof(lie_pending_rows_status)) || touches(p,out,sizeof(*out)))
        return fail(e,LIE_INVALID,"Invalid pending-row snapshot destination");
    lie_pending_rows_status v=p->status;v.pending_streams=0;
    for(uint32_t i=0;i<p->options.max_streams;++i)if(p->registered[i].count || p->registered[i].saved_count)++v.pending_streams;
    *out=v;return LIE_OK;
}
lie_status lie_pending_rows_configuration(lie_pending_rows *p, lie_pending_rows_options *out, lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!range(out,sizeof(*out),_Alignof(lie_pending_rows_options)) || touches(p,out,sizeof(*out)))
        return fail(e,LIE_INVALID,"Invalid pending-row configuration destination");
    *out=p->options;return LIE_OK;
}
lie_status lie_pending_rows_hold(lie_pending_rows *p, lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(p->status.holds==UINT32_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Pending-row hold counter exhausted");
    ++p->status.holds;return LIE_OK;
}
lie_status lie_pending_rows_release(lie_pending_rows *p, lie_error *e) {
    lie_status s=check(p,1,e);if(s!=LIE_OK)return s;
    if(!p->status.holds)return fail(e,LIE_INVALID,"Pending-row owner has no external hold");
    --p->status.holds;return LIE_OK;
}
lie_status lie_pending_rows_add(lie_pending_rows *p, uint64_t id, lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!id || p->status.phase!=LIE_PENDING_IDLE || find(p,id)!=p->options.max_streams)
        return fail(e,LIE_INVALID,"Pending-row stream is duplicate or owner is active");
    for(uint32_t i=0;i<p->options.max_streams;++i)if(!p->registered[i].id) {
        p->registered[i]=(stream_entry){.id=id};++p->status.registered_streams;return LIE_OK;
    }
    return fail(e,LIE_RESOURCE_LIMIT,"Pending-row stream capacity exhausted");
}
lie_status lie_pending_rows_remove(lie_pending_rows *p, uint64_t id, uint32_t discard, lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    uint32_t at=find(p,id);
    if(!id || discard>1 || p->status.phase!=LIE_PENDING_IDLE || at==p->options.max_streams)
        return fail(e,LIE_INVALID,"Pending-row stream cannot be removed");
    if((p->registered[at].count || p->registered[at].saved_count) && !discard)
        return fail(e,LIE_RESOURCE_LIMIT,"Accepted pending rows still retain this context");
    p->registered[at]=(stream_entry){0};--p->status.registered_streams;return LIE_OK;
}
lie_status lie_pending_rows_replay_info(lie_pending_rows *p,uint64_t id,lie_pending_rows_replay *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    uint32_t at=find(p,id);
    if(p->status.phase!=LIE_PENDING_IDLE || !id || at==p->options.max_streams ||
       !range(out,sizeof(*out),_Alignof(lie_pending_rows_replay)) || touches(p,out,sizeof(*out)))
        return fail(e,LIE_INVALID,"Invalid idle accepted replay metadata result");
    stream_entry v=p->registered[at];
    *out=v.saved_count?(lie_pending_rows_replay){0,v.saved_count,UINT32_MAX,1,{p,id,v.saved_serial}}:
        (lie_pending_rows_replay){v.base,v.count,1u-p->status.current_parity,0,{0}};
    return LIE_OK;
}
lie_status lie_pending_rows_replay_detach(lie_pending_rows *p,uint64_t id,lie_pending_rows_saved *out,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    uint32_t at=find(p,id);
    if(p->status.phase!=LIE_PENDING_IDLE || !id || at==p->options.max_streams ||
       !range(out,sizeof(*out),_Alignof(lie_pending_rows_saved)) || touches(p,out,sizeof(*out)) ||
       p->replay_serial==UINT64_MAX || !p->registered[at].count || p->registered[at].saved_count)
        return fail(e,LIE_INVALID,"Accepted replay cannot transfer to an external operand loan");
    stream_entry *v=p->registered+at;v->saved_count=v->count;v->count=v->base=0;v->saved_serial=++p->replay_serial;
    *out=(lie_pending_rows_saved){p,id,v->saved_serial};return LIE_OK;
}
lie_status lie_pending_rows_replay_attach(lie_pending_rows *p,lie_pending_rows_saved saved,uint32_t base,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    uint32_t at=find(p,saved.id);
    if(p->status.phase!=LIE_PENDING_IDLE || saved.owner!=p || !saved.id || !saved.serial || at==p->options.max_streams)
        return fail(e,LIE_INVALID,"Invalid saved replay owner or identity");
    stream_entry *v=p->registered+at;uint32_t count=v->saved_count;
    if(!count || v->count || saved.serial!=v->saved_serial || base>p->options.max_rows || count>p->options.max_rows-base)
        return fail(e,LIE_INVALID,"Stale or out-of-range saved replay restoration");
    for(uint32_t i=0;i<p->options.max_streams;++i) {
        stream_entry other=p->registered[i];
        if(other.count && base<other.base+other.count && other.base<base+count)
            return fail(e,LIE_INVALID,"Saved replay restoration overlaps a resident accepted prefix");
    }
    v->base=base;v->count=count;v->saved_count=0;v->saved_serial=0;
    if(base+count>p->preceding_rows)p->preceding_rows=base+count;
    return LIE_OK;
}
lie_status lie_pending_rows_begin(lie_pending_rows *p, const lie_pending_rows_input *in,
                                 uint32_t n, lie_pending_rows_ticket *out, lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(p->status.phase!=LIE_PENDING_IDLE || p->status.generation==UINT64_MAX || !n || n>p->options.max_streams ||
       !range(in,(size_t)n*sizeof(*in),_Alignof(lie_pending_rows_input)) ||
       !range(out,sizeof(*out),_Alignof(lie_pending_rows_ticket)) || touches(p,in,(size_t)n*sizeof(*in)) ||
       touches(p,out,sizeof(*out)) || overlaps(in,(size_t)n*sizeof(*in),out,sizeof(*out)))
        return fail(e,LIE_INVALID,"Pending rows cannot begin this cohort");
    uint32_t rows=0;
    for(uint32_t i=0;i<n;++i) {
        if(!in[i].id || !in[i].rows || in[i].rows>p->options.max_rows-rows || find(p,in[i].id)==p->options.max_streams)
            return fail(e,LIE_INVALID,"Invalid pending-row segment or stable identity");
        for(uint32_t j=0;j<i;++j)if(in[j].id==in[i].id)
            return fail(e,LIE_INVALID,"Duplicate pending-row cohort identity");
        if(p->registered[find(p,in[i].id)].saved_count)
            return fail(e,LIE_RESOURCE_LIMIT,"A selected stream still owns detached replay operands");
        rows+=in[i].rows;
    }
    for(uint32_t i=0;i<p->options.max_streams;++i)if(p->registered[i].count) {
        uint32_t j=0;while(j<n && in[j].id!=p->registered[i].id)++j;
        if(j==n)return fail(e,LIE_RESOURCE_LIMIT,"An omitted stream still owns preceding scratch rows");
    }
    uint32_t base=0;
    for(uint32_t i=0;i<n;++i) {
        stream_entry old=p->registered[find(p,in[i].id)];
        p->active[i]=(lie_pending_rows_segment){in[i].id,in[i].rows,base,old.base,old.count};base+=in[i].rows;
    }
    p->status.streams=n;p->status.rows=rows;p->status.layers_attempted=0;p->status.cancelled=0;
    ++p->status.generation;p->status.phase=LIE_PENDING_ACTIVE;p->outcome=LIE_PENDING_UNCERTAIN;
    *out=(lie_pending_rows_ticket){p,p->status.generation};return LIE_OK;
}
lie_status lie_pending_rows_borrow(lie_pending_rows *p, lie_pending_rows_ticket t, lie_pending_rows_view *out, lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!ticket(p,t) || p->status.phase==LIE_PENDING_IDLE || !range(out,sizeof(*out),_Alignof(lie_pending_rows_view)) ||
       touches(p,out,sizeof(*out)))return fail(e,LIE_INVALID,"Invalid pending-row cohort loan");
    *out=(lie_pending_rows_view){p->active,p->status.streams,p->status.rows,p->options.layers,
                                p->status.current_parity,p->preceding_rows};return LIE_OK;
}
lie_status lie_pending_rows_attempt(lie_pending_rows *p, lie_pending_rows_ticket t, uint32_t layer, lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!ticket(p,t) || p->status.phase!=LIE_PENDING_ACTIVE || layer!=p->status.layers_attempted || layer>=p->options.layers)
        return fail(e,LIE_INVALID,"Invalid pending-row layer order or ticket");
    if(p->status.cancelled)return fail(e,LIE_CANCELLED,"Pending-row cohort was cancelled");
    ++p->status.layers_attempted;return LIE_OK;
}
lie_status lie_pending_rows_cancel(lie_pending_rows *p, lie_pending_rows_ticket t, lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!ticket(p,t) || p->status.phase==LIE_PENDING_IDLE || p->status.phase==LIE_PENDING_COMMITTING)
        return fail(e,LIE_INVALID,"Pending-row cancellation cannot revoke an admitted commit");
    p->status.cancelled=1;return LIE_OK;
}
lie_status lie_pending_rows_seal(lie_pending_rows *p, lie_pending_rows_ticket t, lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!ticket(p,t) || p->status.phase!=LIE_PENDING_ACTIVE)return fail(e,LIE_INVALID,"Pending rows cannot seal this ticket");
    p->status.phase=LIE_PENDING_SEALED;return LIE_OK;
}
lie_status lie_pending_rows_complete(lie_pending_rows *p, lie_pending_rows_ticket t, uint32_t outcome, lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!ticket(p,t) || p->status.phase!=LIE_PENDING_SEALED || outcome>LIE_PENDING_UNCERTAIN ||
       (outcome==LIE_PENDING_EXECUTED && p->status.layers_attempted!=p->options.layers))
        return fail(e,LIE_INVALID,"Invalid pending-row completion proof");
    p->outcome=outcome;p->status.phase=outcome==LIE_PENDING_UNCERTAIN?LIE_PENDING_FAILED:LIE_PENDING_READY;
    return outcome==LIE_PENDING_UNCERTAIN?fail(e,LIE_BACKEND_FAILED,"Uncertain pending replay requires owner drain/retirement"):LIE_OK;
}
static void idle(lie_pending_rows *p) {
    p->status.phase=LIE_PENDING_IDLE;p->status.streams=p->status.rows=p->status.layers_attempted=p->status.cancelled=0;
}
static lie_status acceptance(lie_pending_rows *p, lie_pending_rows_ticket t, const int32_t *kept, uint32_t n, lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!ticket(p,t) || p->queued_generation || p->status.phase!=LIE_PENDING_READY || p->outcome!=LIE_PENDING_EXECUTED || n!=p->status.streams ||
       !range(kept,(size_t)n*4,_Alignof(int32_t)) || touches(p,kept,(size_t)n*4) || p->status.accepted_rounds==UINT64_MAX)
        return fail(e,LIE_INVALID,"Pending rows cannot accept this frontier");
    if(p->status.cancelled)return fail(e,LIE_CANCELLED,"Cancelled pending rows cannot be accepted");
    for(uint32_t i=0;i<n;++i)if(kept[i]<0 || (uint32_t)kept[i]>p->active[i].rows)
        return fail(e,LIE_INVALID,"Accepted pending-row prefix exceeds its segment");
    return LIE_OK;
}
static void publish(lie_pending_rows *p,const int32_t *kept) {
    for(uint32_t i=0;i<p->status.streams;++i) {
        stream_entry *v=&p->registered[find(p,p->active[i].id)];v->base=p->active[i].base;v->count=(uint32_t)kept[i];
    }
    p->preceding_rows=p->status.rows;p->status.current_parity=1u-p->status.current_parity;
    ++p->status.accepted_rounds;idle(p);
}
lie_status lie_pending_rows_accept(lie_pending_rows *p, lie_pending_rows_ticket t, const int32_t *kept, uint32_t n, lie_error *e) {
    lie_status s=acceptance(p,t,kept,n,e);if(s!=LIE_OK)return s;
    publish(p,kept);return LIE_OK;
}
lie_status lie_pending_rows_prepare_accept(lie_pending_rows *p,lie_pending_rows_ticket t,const int32_t *kept,uint32_t n,lie_error *e) {
    lie_status s=acceptance(p,t,kept,n,e);if(s!=LIE_OK)return s;
    memcpy(p->prepared,kept,(size_t)n*sizeof(*kept));p->status.phase=LIE_PENDING_COMMITTING;return LIE_OK;
}
lie_status lie_pending_rows_finish_accept(lie_pending_rows *p,lie_pending_rows_ticket t,uint32_t success,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!ticket(p,t) || p->status.phase!=LIE_PENDING_COMMITTING || success>1u)
        return fail(e,LIE_INVALID,"Pending rows have no admitted acceptance commit");
    if(!success) {
        p->status.phase=LIE_PENDING_FAILED;
        return fail(e,LIE_BACKEND_FAILED,"Uncertain acceptance commit requires owner drain/retirement");
    }
    publish(p,p->prepared);return LIE_OK;
}
lie_status lie_pending_rows_publish_queued_accept(lie_pending_rows *p,lie_pending_rows_ticket t,lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!ticket(p,t) || p->status.phase!=LIE_PENDING_COMMITTING || p->queued_generation)
        return fail(e,LIE_INVALID,"Pending rows have no publishable queued acceptance");
    publish(p,p->prepared);p->queued_generation=t.generation;return LIE_OK;
}
lie_status lie_pending_rows_settle_queued_accept(lie_pending_rows *p,lie_pending_rows_ticket t,uint32_t success,lie_error *e) {
    lie_status s=check(p,1,e);if(s!=LIE_OK)return s;
    if(t.owner!=p || !t.generation || t.generation!=p->queued_generation || success>1u)
        return fail(e,LIE_INVALID,"Pending rows have no matching queued acceptance result");
    p->queued_generation=0;
    if(!success) {
        p->status.phase=LIE_PENDING_FAILED;
        return fail(e,LIE_BACKEND_FAILED,"Queued acceptance failed; dependent rounds require owner drain");
    }
    return LIE_OK;
}
lie_status lie_pending_rows_queued_generation(lie_pending_rows *p,uint64_t *out,lie_error *e) {
    lie_status s=check(p,1,e);if(s!=LIE_OK)return s;
    if(!range(out,sizeof(*out),_Alignof(uint64_t)) || touches(p,out,sizeof(*out)))
        return fail(e,LIE_INVALID,"Invalid queued-acceptance generation output");
    *out=p->queued_generation;return LIE_OK;
}
lie_status lie_pending_rows_discard(lie_pending_rows *p, lie_pending_rows_ticket t, lie_error *e) {
    lie_status s=check(p,0,e);if(s!=LIE_OK)return s;
    if(!ticket(p,t) || p->status.phase!=LIE_PENDING_READY)return fail(e,LIE_INVALID,"Pending rows are not complete for discard");
    if(p->outcome==LIE_PENDING_EXECUTED)for(uint32_t i=0;i<p->status.streams;++i) {
        stream_entry *v=&p->registered[find(p,p->active[i].id)];v->base=v->count=0;
    }
    idle(p);return LIE_OK;
}
lie_status lie_pending_rows_close(lie_pending_rows **out, lie_error *e) {
    if(!out || !range(out,sizeof(*out),_Alignof(lie_pending_rows *)))return fail(e,LIE_INVALID,"Missing pending-row handle");
    lie_pending_rows *p=*out;if(!p)return LIE_OK;
    lie_status s=check(p,1,e);if(s!=LIE_OK)return s;
    if(touches(p,out,sizeof(*out)) || p->status.holds || p->queued_generation ||
       (p->status.phase!=LIE_PENDING_IDLE && p->status.phase!=LIE_PENDING_FAILED))
        return fail(e,LIE_INVALID,"Pending-row owner still retains submitted work");
    if(p->status.phase==LIE_PENDING_IDLE)for(uint32_t i=0;i<p->options.max_streams;++i)if(p->registered[i].saved_count)
        return fail(e,LIE_RESOURCE_LIMIT,"Detached accepted replay operands still retain this owner");
    free(p);*out=NULL;return LIE_OK;
}
