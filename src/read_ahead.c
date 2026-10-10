/* SPDX-License-Identifier: MIT */
#include "lie/read_ahead.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { EMPTY,PENDING,READY };
typedef struct {
    uint32_t phase,cached,consumer;
    uint64_t generation;size_t key_bytes;
    lie_io *queue;lie_io_ticket io;lie_io_result result;
} ahead_slot;
struct lie_read_ahead {
    pthread_t owner;lie_io *io,*direct;lie_read_ahead_reader reader;void *context;
    lie_read_ahead_options options;lie_read_ahead_state state;
    size_t keys_offset,key_stride;
    uint64_t generation;
};
typedef struct {
    lie_read_ahead_reader reader;void *context;
    const void *key;size_t key_bytes;uint32_t slot;
} ahead_job;
static lie_status fail(lie_error *e,lie_status r,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return r;
}
static lie_status owner(lie_read_ahead *a,lie_error *e) {
    if(!a)return fail(e,LIE_INVALID,"Missing read-ahead owner");
    return pthread_equal(a->owner,pthread_self())?LIE_OK:fail(e,LIE_WRONG_OWNER,"Read-ahead belongs to another thread");
}
static lie_status broken(lie_read_ahead *a,lie_error *e,const char *m) {
    a->state.failed=1;return fail(e,LIE_BACKEND_FAILED,m);
}
static void increment(uint64_t *n) { if(*n!=UINT64_MAX)++*n; }
static ahead_slot *slot(lie_read_ahead *a,uint32_t i) { return (ahead_slot*)(a+1)+i; }
static void *key(lie_read_ahead *a,uint32_t i) { return (char*)a+a->keys_offset+(size_t)i*a->key_stride; }
static int same(lie_read_ahead *a,uint32_t i,const void *k,size_t bytes) {
    return slot(a,i)->key_bytes==bytes && (!bytes || !memcmp(key(a,i),k,bytes));
}
static lie_status dimensions(const lie_read_ahead_options *o,size_t *total,size_t *offset,size_t *stride,lie_error *e) {
    if(!o || !total || !o->depth || o->depth>=o->slots || o->slots>256 || !o->key_bytes || o->key_bytes>SIZE_MAX-15)
        return fail(e,LIE_INVALID,"Invalid read-ahead plan");
    size_t at=sizeof(lie_read_ahead)+(size_t)o->slots*sizeof(ahead_slot);
    if(at>SIZE_MAX-15)return fail(e,LIE_INVALID,"Read-ahead metadata overflows");
    at=(at+15)&~(size_t)15;size_t step=(o->key_bytes+15)&~(size_t)15;
    if(step>(SIZE_MAX-at)/o->slots)return fail(e,LIE_INVALID,"Read-ahead key storage overflows");
    *total=at+step*o->slots;if(offset)*offset=at;if(stride)*stride=step;
    return LIE_OK;
}
lie_status lie_read_ahead_plan(const lie_read_ahead_options *o,size_t *out,lie_error *e) {
    return dimensions(o,out,NULL,NULL,e);
}
size_t lie_read_ahead_argument_bytes(void) { return sizeof(ahead_job); }
lie_status lie_read_ahead_create_split(lie_io *q,lie_io *direct,const lie_read_ahead_options *o,lie_read_ahead_reader reader,void *context,lie_read_ahead **out,lie_error *e) {
    if(!q || !direct || !out || *out || !reader)return fail(e,LIE_INVALID,"Invalid read-ahead destination");
    if(!lie_io_is_owner(q) || !lie_io_is_owner(direct))return fail(e,LIE_WRONG_OWNER,"Read-ahead I/O belongs to another thread");
    size_t bytes,offset,stride;lie_status r=dimensions(o,&bytes,&offset,&stride,e);if(r!=LIE_OK)return r;
    if(bytes>o->memory_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Read-ahead exceeds memory budget");
    lie_io_state io,ordinary;if(lie_io_snapshot(q,&io)!=LIE_IO_OK || io.stopping || io.argument_bytes<sizeof(ahead_job) ||
                              lie_io_snapshot(direct,&ordinary)!=LIE_IO_OK || ordinary.stopping || ordinary.argument_bytes<sizeof(ahead_job))
        return fail(e,LIE_INVALID,"Read-ahead requires compatible live I/O");
    lie_read_ahead *a=calloc(1,bytes);if(!a)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate read-ahead storage");
    a->owner=pthread_self();a->io=q;a->direct=direct;a->reader=reader;a->context=context;a->options=*o;
    a->keys_offset=offset;a->key_stride=stride;
    a->state=(lie_read_ahead_state){.storage_bytes=bytes,.key_bytes=o->key_bytes,.depth=o->depth,.slots=o->slots};
    *out=a;return LIE_OK;
}
lie_status lie_read_ahead_create(lie_io *q,const lie_read_ahead_options *o,lie_read_ahead_reader reader,void *context,lie_read_ahead **out,lie_error *e) {
    return lie_read_ahead_create_split(q,q,o,reader,context,out,e);
}
int lie_read_ahead_fd(const lie_read_ahead *a,unsigned kind) { return a && kind<2?lie_io_fd(kind?a->direct:a->io):-1; }
static lie_status retire(lie_read_ahead *a,ahead_slot *s,lie_error *e) {
    if(lie_io_release(s->queue,s->io)!=LIE_IO_OK)return broken(a,e,"Cannot release read-ahead I/O result");
    *s=(ahead_slot){0};return LIE_OK;
}
lie_status lie_read_ahead_poll(lie_read_ahead *a,lie_error *e) {
    lie_status r=owner(a,e);if(r!=LIE_OK)return r;
    for(uint32_t i=0;i<a->options.slots;++i) {
        ahead_slot *s=slot(a,i);
        if(s->phase==PENDING) {
            lie_io_result out;lie_io_status ir=lie_io_take_ticket(s->queue,s->io,&out);
            if(ir==LIE_IO_WOULD_BLOCK)continue;
            if(ir!=LIE_IO_OK)return broken(a,e,"Cannot claim read-ahead I/O result");
            s->result=out;s->phase=READY;
        }
        if(s->phase==READY && !s->cached && !s->consumer) { r=retire(a,s,e);if(r!=LIE_OK)return r; }
    }
    return LIE_OK;
}
static lie_status input(lie_read_ahead *a,const void *k,size_t bytes,lie_error *e) {
    lie_status r=owner(a,e);if(r!=LIE_OK)return r;
    if(a->state.failed)return fail(e,LIE_BACKEND_FAILED,"Read-ahead owner is poisoned");
    if(a->state.stopping)return fail(e,LIE_INVALID,"Read-ahead is stopping");
    if((!k && bytes) || bytes>a->options.key_bytes)return fail(e,LIE_INVALID,"Invalid read-ahead byte key");
    return LIE_OK;
}
static lie_status run(const lie_io_task *task,void *args,size_t bytes,lie_error *e) {
    if(!args || bytes!=sizeof(ahead_job))return fail(e,LIE_INVALID,"Invalid read-ahead I/O descriptor");
    const ahead_job *j=args;
    return j->reader(task,j->key,j->key_bytes,j->slot,j->context,e);
}
static lie_status submit(lie_read_ahead *a,const void *k,size_t bytes,uint32_t cached,lie_read_ahead_ticket *out,uint32_t *accepted,lie_error *e) {
    *accepted=0;uint32_t i;
    for(i=0;i<a->options.slots && slot(a,i)->phase!=EMPTY;++i) {}
    if(i==a->options.slots)return LIE_OK;
    if(a->generation==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Read-ahead ticket space is exhausted");
    ahead_slot *s=slot(a,i);if(bytes)memcpy(key(a,i),k,bytes);
    ahead_job j={a->reader,a->context,key(a,i),bytes,i};lie_io_ticket t;
    lie_io *q=cached?a->io:a->direct;lie_io_status ir=lie_io_submit(q,run,&j,sizeof(j),&t);
    if(ir==LIE_IO_WOULD_BLOCK)return LIE_OK;
    if(ir!=LIE_IO_OK)return broken(a,e,"Cannot submit read-ahead I/O");
    *s=(ahead_slot){.phase=PENDING,.cached=cached,.consumer=!cached,.generation=++a->generation,.key_bytes=bytes,.queue=q,.io=t};
    increment(&a->state.submitted);
    if(out)*out=(lie_read_ahead_ticket){a,s->generation,i};
    *accepted=1;return LIE_OK;
}
lie_status lie_read_ahead_prefetch(lie_read_ahead *a,const void *k,size_t bytes,uint32_t *accepted,lie_error *e) {
    lie_status r=input(a,k,bytes,e);if(r!=LIE_OK)return r;
    if(!accepted)return fail(e,LIE_INVALID,"Missing read-ahead admission output");
    r=lie_read_ahead_poll(a,e);if(r!=LIE_OK)return r;
    uint32_t count=0,old=0;uint64_t first=UINT64_MAX;
    for(uint32_t i=0;i<a->options.slots;++i)if(slot(a,i)->cached) {
        if(same(a,i,k,bytes)) { increment(&a->state.duplicates);*accepted=1;return LIE_OK; }
        ++count;if(slot(a,i)->generation<first) { first=slot(a,i)->generation;old=i; }
    }
    r=submit(a,k,bytes,1,NULL,accepted,e);if(r!=LIE_OK || !*accepted)return r;
    if(count>=a->options.depth) {
        ahead_slot *s=slot(a,old);s->cached=0;increment(&a->state.evicted);
        if(s->phase==READY)return retire(a,s,e);
    }
    return LIE_OK;
}
lie_status lie_read_ahead_gather(lie_read_ahead *a,const void *k,size_t bytes,lie_read_ahead_ticket *out,uint32_t *accepted,lie_error *e) {
    lie_status r=input(a,k,bytes,e);if(r!=LIE_OK)return r;
    if(!out || !accepted)return fail(e,LIE_INVALID,"Missing read-ahead gather output");
    r=lie_read_ahead_poll(a,e);if(r!=LIE_OK)return r;
    for(uint32_t i=0;i<a->options.slots;++i)if(slot(a,i)->cached && same(a,i,k,bytes)) {
        ahead_slot *s=slot(a,i);s->cached=0;s->consumer=1;
        *out=(lie_read_ahead_ticket){a,s->generation,i};*accepted=1;increment(&a->state.hits);return LIE_OK;
    }
    r=submit(a,k,bytes,0,out,accepted,e);if(r==LIE_OK && *accepted)increment(&a->state.misses);
    return r;
}
static ahead_slot *match(lie_read_ahead *a,lie_read_ahead_ticket t) {
    if(t.owner!=a || !t.generation || t.slot>=a->options.slots)return NULL;
    ahead_slot *s=slot(a,t.slot);return s->consumer && s->generation==t.generation?s:NULL;
}
lie_status lie_read_ahead_observe(lie_read_ahead *a,lie_read_ahead_ticket t,lie_read_ahead_result *out,lie_error *e) {
    lie_status r=owner(a,e);if(r!=LIE_OK)return r;
    if(!out || !match(a,t))return fail(e,LIE_INVALID,"Inactive read-ahead consumer ticket");
    r=lie_read_ahead_poll(a,e);if(r!=LIE_OK)return r;
    ahead_slot *s=match(a,t);
    *out=(lie_read_ahead_result){.ready=s->phase==READY,.key=key(a,t.slot),.key_bytes=s->key_bytes,.slot=t.slot};
    if(out->ready) { out->status=s->result.status;out->error=s->result.error;out->cancelled=s->result.cancelled;out->invoked=s->result.invoked; }
    return LIE_OK;
}
lie_status lie_read_ahead_release(lie_read_ahead *a,lie_read_ahead_ticket t,lie_error *e) {
    lie_status r=owner(a,e);if(r!=LIE_OK)return r;
    ahead_slot *s=match(a,t);if(!s || s->phase!=READY)return fail(e,LIE_INVALID,"Read-ahead consumer has not completed");
    return retire(a,s,e);
}
lie_status lie_read_ahead_cancel(lie_read_ahead *a,lie_read_ahead_ticket t,lie_error *e) {
    lie_status r=owner(a,e);if(r!=LIE_OK)return r;
    ahead_slot *s=match(a,t);if(!s)return fail(e,LIE_INVALID,"Inactive read-ahead consumer ticket");
    if(s->phase==READY)return LIE_OK; /* Downstream owns an already claimed loan. */
    lie_io_status ir=lie_io_cancel(s->queue,s->io);
    return ir==LIE_IO_OK?LIE_OK:broken(a,e,"Cannot cancel read-ahead I/O");
}
lie_status lie_read_ahead_snapshot(lie_read_ahead *a,lie_read_ahead_state *out,lie_error *e) {
    lie_status r=owner(a,e);if(r!=LIE_OK)return r;
    if(!out)return fail(e,LIE_INVALID,"Missing read-ahead snapshot");
    *out=a->state;
    for(uint32_t i=0;i<a->options.slots;++i) {
        ahead_slot *s=slot(a,i);out->cached+=s->cached;out->consumers+=s->consumer;
        out->pending+=s->phase==PENDING;out->ready+=s->phase==READY;
        out->retiring+=s->phase!=EMPTY && !s->cached && !s->consumer;
    }
    return LIE_OK;
}
lie_status lie_read_ahead_stop(lie_read_ahead *a,lie_error *e) {
    lie_status r=owner(a,e);if(r!=LIE_OK)return r;a->state.stopping=1;
    for(uint32_t i=0;i<a->options.slots;++i) {
        ahead_slot *s=slot(a,i);s->cached=0;
        if(s->phase==PENDING && lie_io_cancel(s->queue,s->io)!=LIE_IO_OK)return broken(a,e,"Cannot stop read-ahead I/O");
    }
    return lie_read_ahead_poll(a,e);
}
lie_status lie_read_ahead_close(lie_read_ahead **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing read-ahead handle");
    lie_read_ahead *a=*out;if(!a)return LIE_OK;lie_status r=owner(a,e);if(r!=LIE_OK)return r;
    for(uint32_t i=0;i<a->options.slots;++i)if(slot(a,i)->consumer)return fail(e,LIE_INVALID,"Read-ahead has consumer loans");
    r=lie_read_ahead_stop(a,e);if(r!=LIE_OK)return r;
    for(uint32_t i=0;i<a->options.slots;++i)if(slot(a,i)->phase!=EMPTY)return fail(e,LIE_INVALID,"Read-ahead is waiting for I/O retirement");
    free(a);*out=NULL;return LIE_OK;
}
