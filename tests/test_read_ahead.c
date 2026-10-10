/* SPDX-License-Identifier: MIT */
/* Real asynchronous I/O, synthetic byte reader only; no model/GPU forward. */
#include "lie/read_ahead.h"
#include <assert.h>
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
typedef struct {
    pthread_mutex_t mutex;pthread_cond_t condition;
    uint32_t gate,started,open,calls;
    uint64_t ids[64][4],outputs[8][4];size_t counts[64];
} reader;
static lie_error error;static atomic_uint allocations;static atomic_int no_allocate;
void *__real_calloc(size_t,size_t);
void *__wrap_calloc(size_t n,size_t size) { assert(!atomic_load(&no_allocate));atomic_fetch_add(&allocations,1);return __real_calloc(n,size); }
static void ok(lie_status r) { if(r!=LIE_OK)fprintf(stderr,"LIE: %s (%u)\n",error.message,(unsigned)r);assert(r==LIE_OK); }
static void initialize(reader *r,uint32_t gate) {
    *r=(reader){.gate=gate};assert(!pthread_mutex_init(&r->mutex,NULL));assert(!pthread_cond_init(&r->condition,NULL));
}
static void destroy(reader *r) { assert(!pthread_cond_destroy(&r->condition));assert(!pthread_mutex_destroy(&r->mutex)); }
static lie_status read_rows(const lie_io_task *task,const void *key,size_t bytes,uint32_t slot,void *context,lie_error *e) {
    reader *r=context;assert(bytes%8==0 && bytes<=32 && slot<8 && (uintptr_t)key%8==0);
    uint64_t copied[4]={0};memcpy(copied,key,bytes);
    assert(!pthread_mutex_lock(&r->mutex));uint32_t ordinal=r->calls++;assert(ordinal<64);
    r->counts[ordinal]=bytes/8;memcpy(r->ids[ordinal],copied,bytes);
    if(r->gate && !ordinal) {
        r->started=1;assert(!pthread_cond_broadcast(&r->condition));
        while(!r->open)assert(!pthread_cond_wait(&r->condition,&r->mutex));
    }
    assert(!pthread_mutex_unlock(&r->mutex));
    if(lie_io_task_cancelled(task))return LIE_CANCELLED;
    if(bytes && copied[0]==666) { strcpy(e->message,"Synthetic read failure");return LIE_BACKEND_FAILED; }
    for(size_t i=0;i<bytes/8;++i)r->outputs[slot][i]=copied[i]*3;
    return LIE_OK;
}
static void wait_started(reader *r) {
    struct timespec deadline;assert(!clock_gettime(CLOCK_REALTIME,&deadline));deadline.tv_sec+=5;
    assert(!pthread_mutex_lock(&r->mutex));
    while(!r->started)assert(!pthread_cond_timedwait(&r->condition,&r->mutex,&deadline));
    assert(!pthread_mutex_unlock(&r->mutex));
}
static void open_gate(reader *r) { assert(!pthread_mutex_lock(&r->mutex));r->open=1;assert(!pthread_cond_broadcast(&r->condition));assert(!pthread_mutex_unlock(&r->mutex)); }
static void wait_io(lie_io *q) {
    struct pollfd fd={lie_io_fd(q),POLLIN,0};int n;do { n=poll(&fd,1,5000); } while(n<0 && errno==EINTR);
    assert(n==1 && (fd.revents&POLLIN));
}
static lie_io *queue(uint32_t slots) {
    lie_io *q=NULL;lie_io_options o={slots,lie_read_ahead_argument_bytes(),1024*1024,1};assert(lie_io_create(&o,&q)==LIE_IO_OK);return q;
}
static lie_read_ahead *ahead(lie_io *q,reader *r,uint32_t slots) {
    lie_read_ahead_options o={2,slots,32,SIZE_MAX};lie_read_ahead *a=NULL;ok(lie_read_ahead_create(q,&o,read_rows,r,&a,&error));return a;
}
static lie_read_ahead_state state(lie_read_ahead *a) { lie_read_ahead_state s;ok(lie_read_ahead_snapshot(a,&s,&error));return s; }
static void prefetch(lie_read_ahead *a,uint64_t id) { uint32_t accepted=99;ok(lie_read_ahead_prefetch(a,&id,8,&accepted,&error));assert(accepted==1); }
static lie_read_ahead_ticket gather(lie_read_ahead *a,const uint64_t *ids,size_t count) {
    lie_read_ahead_ticket t={0};uint32_t accepted=99;ok(lie_read_ahead_gather(a,ids,count*8,&t,&accepted,&error));assert(accepted==1 && t.owner==a && t.generation);return t;
}
static lie_read_ahead_result result(lie_read_ahead *a,lie_io *q,lie_read_ahead_ticket t) {
    lie_read_ahead_result out;
    for(;;) { assert(lie_io_drain(q)==LIE_IO_OK);ok(lie_read_ahead_observe(a,t,&out,&error));if(out.ready)return out;wait_io(q); }
}
static void close_ahead(lie_read_ahead **a,lie_io *q) {
    while(*a) { assert(lie_io_drain(q)==LIE_IO_OK);lie_status r=lie_read_ahead_close(a,&error);if(r==LIE_OK)break;assert(r==LIE_INVALID && *a);wait_io(q); }
}
static void close_queue(lie_io **q) {
    assert(lie_io_stop(*q)==LIE_IO_OK);
    for(;;) { assert(lie_io_drain(*q)==LIE_IO_OK);lie_io_state s;assert(lie_io_snapshot(*q,&s)==LIE_IO_OK);if(s.worker_done)break;wait_io(*q); }
    assert(lie_io_close(q)==LIE_IO_OK);
}
static void trace(const char *name,reader *r,const uint64_t *values,size_t n) {
    printf("{\"scope\":\"read-ahead-synthetic-host\",\"case\":\"%s\",\"calls\":[",name);
    for(uint32_t i=0;i<r->calls;++i) {
        printf("%s[",i?",":"");for(size_t j=0;j<r->counts[i];++j)printf("%s%llu",j?",":"",(unsigned long long)r->ids[i][j]);printf("]");
    }
    printf("],\"values\":[");for(size_t i=0;i<n;++i)printf("%s%llu",i?",":"",(unsigned long long)values[i]);puts("]}");
}
static void eviction(void) {
    reader r;initialize(&r,1);lie_io *q=queue(8);lie_read_ahead *a=ahead(q,&r,8);
    atomic_store(&no_allocate,1);prefetch(a,0);wait_started(&r);prefetch(a,1);prefetch(a,0);prefetch(a,2);
    lie_read_ahead_state s=state(a);assert(s.cached==2 && s.retiring==1 && s.pending==3 && s.duplicates==1 && s.evicted==1 && s.submitted==3);
    uint64_t id=1;lie_read_ahead_ticket t=gather(a,&id,1);lie_read_ahead_result pending;
    ok(lie_read_ahead_observe(a,t,&pending,&error));assert(!pending.ready && pending.key_bytes==8 && !memcmp(pending.key,&id,8));
    assert(lie_read_ahead_release(a,t,&error)==LIE_INVALID);assert(lie_read_ahead_close(&a,&error)==LIE_INVALID && a && !state(a).stopping);
    open_gate(&r);lie_read_ahead_result got=result(a,q,t);assert(got.status==LIE_OK && !got.cancelled);uint64_t values[4]={r.outputs[t.slot][0]};
    ok(lie_read_ahead_release(a,t,&error));lie_read_ahead_result untouched={.slot=99};assert(lie_read_ahead_observe(a,t,&untouched,&error)==LIE_INVALID && untouched.slot==99);
    const uint64_t rest[]={2,5,0};
    for(unsigned i=0;i<3;++i) { id=rest[i];t=gather(a,&id,1);got=result(a,q,t);assert(got.status==LIE_OK && !got.cancelled);values[i+1]=r.outputs[t.slot][0];ok(lie_read_ahead_release(a,t,&error)); }
    assert(!memcmp(values,(uint64_t[]){3,6,15,0},sizeof(values)));s=state(a);assert(s.hits==2 && s.misses==2 && !s.cached && !s.consumers && !s.pending && !s.retiring);
    atomic_store(&no_allocate,0);assert(r.calls==5 && r.ids[0][0]==0 && r.ids[4][0]==0);trace("eviction",&r,values,4);
    close_ahead(&a,q);close_queue(&q);destroy(&r);
}
static void flatten_and_ownership(void) {
    reader r;initialize(&r,0);lie_io *q=queue(8);lie_read_ahead *a=ahead(q,&r,8);
    uint64_t ids[]={3,7,9,1},original[4];memcpy(original,ids,sizeof(ids));uint32_t accepted;
    ok(lie_read_ahead_prefetch(a,ids,sizeof(ids),&accepted,&error));assert(accepted==1);memset(ids,0,sizeof(ids));
    lie_read_ahead_ticket one=gather(a,original,4);lie_read_ahead_result x=result(a,q,one);assert(x.status==LIE_OK && !memcmp(x.key,original,sizeof(original)));
    lie_read_ahead_ticket two=gather(a,original,4);assert(two.slot!=one.slot);x=result(a,q,two);assert(x.status==LIE_OK);
    uint64_t values[8];memcpy(values,r.outputs[one.slot],32);memcpy(values+4,r.outputs[two.slot],32);assert(!memcmp(values,values+4,32));
    assert(lie_read_ahead_close(&a,&error)==LIE_INVALID && a && !state(a).stopping);
    ok(lie_read_ahead_release(a,one,&error));ok(lie_read_ahead_release(a,two,&error));assert(r.calls==2 && state(a).hits==1 && state(a).misses==1);
    trace("flatten",&r,values,8);close_ahead(&a,q);close_queue(&q);destroy(&r);
}
static void pressure(void) {
    reader r;initialize(&r,0);lie_io *q=queue(1);lie_read_ahead *a=ahead(q,&r,4);prefetch(a,1);
    uint64_t id=2;uint32_t accepted=99;ok(lie_read_ahead_prefetch(a,&id,8,&accepted,&error));assert(!accepted && state(a).cached==1 && state(a).evicted==0 && state(a).submitted==1);
    id=1;lie_read_ahead_ticket t=gather(a,&id,1);lie_read_ahead_result x=result(a,q,t);assert(x.status==LIE_OK);
    lie_read_ahead_ticket sentinel={a,999,99};id=2;ok(lie_read_ahead_gather(a,&id,8,&sentinel,&accepted,&error));assert(!accepted && sentinel.generation==999 && sentinel.slot==99);
    ok(lie_read_ahead_release(a,t,&error));prefetch(a,2);t=gather(a,&id,1);x=result(a,q,t);assert(x.status==LIE_OK);ok(lie_read_ahead_release(a,t,&error));
    close_ahead(&a,q);close_queue(&q);destroy(&r);
}
static void failure(void) {
    reader r;initialize(&r,0);lie_io *q=queue(8);lie_read_ahead *a=ahead(q,&r,8);prefetch(a,666);
    uint64_t id=666;lie_read_ahead_ticket t=gather(a,&id,1);lie_read_ahead_result x=result(a,q,t);
    assert(x.status==LIE_BACKEND_FAILED && !strcmp(x.error.message,"Synthetic read failure") && !state(a).failed);ok(lie_read_ahead_release(a,t,&error));
    prefetch(a,666);prefetch(a,1);prefetch(a,2);id=1;t=gather(a,&id,1);x=result(a,q,t);assert(x.status==LIE_OK);ok(lie_read_ahead_release(a,t,&error));
    id=2;t=gather(a,&id,1);x=result(a,q,t);assert(x.status==LIE_OK && !state(a).failed);ok(lie_read_ahead_release(a,t,&error));
    close_ahead(&a,q);close_queue(&q);destroy(&r);
}
static void cancellation_and_stop(void) {
    reader r;initialize(&r,1);lie_io *q=queue(8);lie_read_ahead *a=ahead(q,&r,8);uint64_t id=7;lie_read_ahead_ticket first=gather(a,&id,1);wait_started(&r);
    id=8;lie_read_ahead_ticket second=gather(a,&id,1);ok(lie_read_ahead_cancel(a,second,&error));
    assert(lie_read_ahead_close(&a,&error)==LIE_INVALID && a && !state(a).stopping);ok(lie_read_ahead_stop(a,&error));
    assert(state(a).consumers==2 && state(a).pending==2);assert(lie_read_ahead_release(a,first,&error)==LIE_INVALID);
    lie_read_ahead_result pending;ok(lie_read_ahead_observe(a,first,&pending,&error));assert(!pending.ready && *(const uint64_t*)pending.key==7);
    open_gate(&r);lie_read_ahead_result x=result(a,q,first);assert(x.status==LIE_CANCELLED && x.cancelled && x.invoked);ok(lie_read_ahead_release(a,first,&error));
    x=result(a,q,second);assert(x.status==LIE_CANCELLED && x.cancelled && !x.invoked);ok(lie_read_ahead_release(a,second,&error));
    assert(r.calls==1);close_ahead(&a,q);close_queue(&q);destroy(&r);
    initialize(&r,1);q=queue(8);a=ahead(q,&r,8);prefetch(a,3);wait_started(&r);
    assert(lie_read_ahead_close(&a,&error)==LIE_INVALID && a && state(a).stopping && state(a).retiring==1);
    open_gate(&r);close_ahead(&a,q);close_queue(&q);destroy(&r);
}
static void *wrong_owner(void *p) { lie_read_ahead_state s={.slots=999};assert(lie_read_ahead_snapshot(p,&s,&error)==LIE_WRONG_OWNER && s.slots==999);return NULL; }
static void bounds_and_shared_queue(void) {
    reader r;initialize(&r,0);lie_io *q=queue(8);lie_read_ahead_options o={2,4,32,SIZE_MAX};size_t bytes=999;
    ok(lie_read_ahead_plan(&o,&bytes,&error));unsigned before=atomic_load(&allocations);o.memory_budget_bytes=bytes-1;lie_read_ahead *a=NULL;
    assert(lie_read_ahead_create(q,&o,read_rows,&r,&a,&error)==LIE_RESOURCE_LIMIT && !a && atomic_load(&allocations)==before);
    o.key_bytes=SIZE_MAX;bytes=999;assert(lie_read_ahead_plan(&o,&bytes,&error)==LIE_INVALID && bytes==999);
    o=(lie_read_ahead_options){2,2,32,SIZE_MAX};assert(lie_read_ahead_plan(&o,&bytes,&error)==LIE_INVALID);
    reader other;initialize(&other,0);a=ahead(q,&r,4);lie_read_ahead *b=ahead(q,&other,4);pthread_t peer;assert(!pthread_create(&peer,NULL,wrong_owner,a));assert(!pthread_join(peer,NULL));
    uint32_t accepted=999;uint64_t bad[5]={0};assert(lie_read_ahead_prefetch(a,bad,sizeof(bad),&accepted,&error)==LIE_INVALID && accepted==999);
    uint64_t id=1;lie_read_ahead_ticket ta=gather(a,&id,1);id=2;lie_read_ahead_ticket tb=gather(b,&id,1);
    lie_read_ahead_result untouched={.slot=999};assert(lie_read_ahead_observe(b,ta,&untouched,&error)==LIE_INVALID && untouched.slot==999);
    assert(result(a,q,ta).status==LIE_OK && result(b,q,tb).status==LIE_OK && r.outputs[ta.slot][0]==3 && other.outputs[tb.slot][0]==6);
    ok(lie_read_ahead_release(a,ta,&error));ok(lie_read_ahead_release(b,tb,&error));
    close_ahead(&a,q);close_ahead(&b,q);close_queue(&q);destroy(&r);destroy(&other);
}
static void independent_lanes(void) {
    reader r;initialize(&r,1);lie_io *future=queue(4),*direct=queue(4);lie_read_ahead *a=NULL;
    lie_read_ahead_options o={2,8,32,SIZE_MAX};ok(lie_read_ahead_create_split(future,direct,&o,read_rows,&r,&a,&error));
    assert(lie_read_ahead_fd(a,0)==lie_io_fd(future) && lie_read_ahead_fd(a,1)==lie_io_fd(direct) && lie_read_ahead_fd(a,2)==-1);
    prefetch(a,3);wait_started(&r);uint64_t id=5;lie_read_ahead_ticket t=gather(a,&id,1);
    lie_read_ahead_result x=result(a,direct,t);assert(x.status==LIE_OK && !x.cancelled && r.outputs[t.slot][0]==15);
    assert(!r.open && state(a).cached==1 && state(a).pending==1);ok(lie_read_ahead_release(a,t,&error));
    open_gate(&r);id=3;t=gather(a,&id,1);x=result(a,future,t);assert(x.status==LIE_OK && r.outputs[t.slot][0]==9);
    ok(lie_read_ahead_release(a,t,&error));assert(r.calls==2 && state(a).hits==1 && state(a).misses==1);
    uint64_t values[]={15,9};trace("independent-lanes",&r,values,2);
    close_ahead(&a,future);close_queue(&direct);close_queue(&future);destroy(&r);
}
int main(void) {
    eviction();flatten_and_ownership();pressure();failure();cancellation_and_stop();bounds_and_shared_queue();independent_lanes();
    puts("Shared read-ahead keys, original depth2 eviction, retained loans, pressure and failure retirement PASS (SYNTHETIC HOST ONLY)");return 0;
}
