/* SPDX-License-Identifier: MIT */
/* CPU-only bounded I/O ownership fixture, never numerical inference. */
#include "lie/io.h"
#include <assert.h>
#include <dirent.h>
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <unistd.h>
static unsigned allocations,creates,joins,fault,fail_create_at,fail_join_at;
void *__real_calloc(size_t,size_t);
void *__wrap_calloc(size_t n,size_t m) { ++allocations;return fault==1?NULL:__real_calloc(n,m); }
int __real_pthread_mutex_init(pthread_mutex_t *,const pthread_mutexattr_t *);
int __wrap_pthread_mutex_init(pthread_mutex_t *p,const pthread_mutexattr_t *a) { return fault==2?ENOMEM:__real_pthread_mutex_init(p,a); }
int __real_pthread_cond_init(pthread_cond_t *,const pthread_condattr_t *);
int __wrap_pthread_cond_init(pthread_cond_t *p,const pthread_condattr_t *a) { return fault==3?ENOMEM:__real_pthread_cond_init(p,a); }
int __real_eventfd(unsigned,int);
int __wrap_eventfd(unsigned v,int flags) { if(fault==4) { errno=EMFILE;return -1; }return __real_eventfd(v,flags); }
int __real_pthread_create(pthread_t *,const pthread_attr_t *,void *(*)(void *),void *);
int __wrap_pthread_create(pthread_t *t,const pthread_attr_t *a,void *(*f)(void *),void *p) { ++creates;return fault==5 || creates==fail_create_at?EAGAIN:__real_pthread_create(t,a,f,p); }
int __real_pthread_join(pthread_t,void **);
int __wrap_pthread_join(pthread_t t,void **p) { ++joins;return fault==6 || joins==fail_join_at?EDEADLK:__real_pthread_join(t,p); }
static unsigned fds(void) { DIR *d=opendir("/proc/self/fd");assert(d);unsigned n=0;while(readdir(d))++n;closedir(d);return n; }
static void readable(int fd) { struct pollfd p={fd,POLLIN,0};int r;do { r=poll(&p,1,5000); } while(r<0 && errno==EINTR);assert(r==1 && (p.revents&POLLIN)); }
static lie_io_state snapshot(lie_io *q) { lie_io_state s;assert(lie_io_snapshot(q,&s)==LIE_IO_OK);return s; }
static lie_io_result take(lie_io *q) {
    for(;;) { assert(lie_io_drain(q)==LIE_IO_OK);lie_io_result r;lie_io_status s=lie_io_take(q,&r);if(s==LIE_IO_OK)return r;assert(s==LIE_IO_WOULD_BLOCK);readable(lie_io_fd(q)); }
}
static void done(lie_io *q) { for(;;) { assert(lie_io_drain(q)==LIE_IO_OK);if(snapshot(q).worker_done)return;readable(lie_io_fd(q)); } }
typedef struct { pthread_mutex_t lock;pthread_cond_t changed;int started;unsigned open,calls,cancelled; } gate;
typedef struct { gate *gate;unsigned value;lie_status status; } request;
static lie_status run(const lie_io_task *task,void *args,size_t n,lie_error *e) {
    assert(n==sizeof(request) && (uintptr_t)args%_Alignof(max_align_t)==0);request *r=args;gate *g=r->gate;
    if(g) {
        pthread_mutex_lock(&g->lock);++g->calls;uint64_t one=1;assert(write(g->started,&one,8)==8);
        while(!g->open)pthread_cond_wait(&g->changed,&g->lock);
        g->cancelled+=lie_io_task_cancelled(task);pthread_mutex_unlock(&g->lock);
    }
    r->value+=100;if(r->status!=LIE_OK)strcpy(e->message,"Injected I/O failure");return r->status;
}
static void gate_init(gate *g) { *g=(gate){0};assert(!pthread_mutex_init(&g->lock,NULL) && !pthread_cond_init(&g->changed,NULL));g->started=eventfd(0,EFD_CLOEXEC);assert(g->started>=0); }
static void gate_started(gate *g) { readable(g->started);uint64_t n;assert(read(g->started,&n,8)==8 && n==1); }
static void gate_open(gate *g) { pthread_mutex_lock(&g->lock);g->open=1;pthread_cond_broadcast(&g->changed);pthread_mutex_unlock(&g->lock); }
static void gate_close(gate *g) { close(g->started);pthread_cond_destroy(&g->changed);pthread_mutex_destroy(&g->lock); }
typedef struct { lie_io *q;lie_io_ticket t; } foreign;
static void *other(void *arg) {
    foreign *f=arg;lie_io *q=f->q;request r={0};lie_io_ticket t;lie_io_result out;
    assert(lie_io_submit(q,run,&r,sizeof(r),&t)==LIE_IO_WRONG_OWNER);
    assert(lie_io_take(q,&out)==LIE_IO_WRONG_OWNER && lie_io_release(q,f->t)==LIE_IO_WRONG_OWNER);
    assert(lie_io_take_ticket(q,f->t,&out)==LIE_IO_WRONG_OWNER);
    assert(lie_io_drain(q)==LIE_IO_WRONG_OWNER && lie_io_close(&q)==LIE_IO_WRONG_OWNER && q==f->q);
    assert(snapshot(q).running==1);assert(lie_io_cancel(q,f->t)==LIE_IO_OK);return NULL;
}
static lie_io *create(unsigned slots) {
    lie_io *q=NULL;lie_io_options o={slots,sizeof(request),SIZE_MAX,0};assert(lie_io_create(&o,&q)==LIE_IO_OK);return q;
}
typedef struct {
    gate g;const lie_io_batch *batch;pthread_t owner;
    unsigned values[64],fail,hold;
} batch_fixture;
static lie_status item(void *arg,uint32_t i,lie_error *e) {
    batch_fixture *f=arg;assert(i<64 && !pthread_equal(f->owner,pthread_self()));
    if(f->batch)assert(f->batch->run(f->batch->context,1,item,arg,e)==LIE_INVALID);
    pthread_mutex_lock(&f->g.lock);
    if(f->hold) {
        uint64_t one=1;assert(write(f->g.started,&one,8)==8);
        while(!f->g.open)pthread_cond_wait(&f->g.changed,&f->g.lock);
    }
    pthread_mutex_unlock(&f->g.lock);
    f->values[i]++;
    if(f->fail && (i==1 || i==3)) { snprintf(e->message,sizeof(e->message),"item%u",i);return LIE_BACKEND_FAILED; }
    return LIE_OK;
}
static lie_status run_batch(const lie_io_task *task,void *arg,size_t bytes,lie_error *e) {
    assert(bytes==sizeof(batch_fixture*));batch_fixture *f;memcpy(&f,arg,bytes);f->batch=lie_io_task_batch(task);
    if(f->batch) {
        assert(f->batch->run(f->batch->context,0,item,f,e)==LIE_INVALID);
        assert(f->batch->run(f->batch->context,65,item,f,e)==LIE_INVALID);
        assert(f->batch->run(f->batch->context,1,NULL,f,e)==LIE_INVALID);
        return f->batch->run(f->batch->context,64,item,f,e);
    }
    for(unsigned i=0;i<64;++i) { lie_status r=item(f,i,e);if(r!=LIE_OK)return r; }
    return LIE_OK;
}
static void pool(void) {
    unsigned before=fds();lie_io_options o={2,sizeof(batch_fixture*),SIZE_MAX,4};lie_io *q=NULL;
    for(unsigned n=1;n<=4;++n) {
        fail_create_at=creates+n;assert(lie_io_create(&o,&q)==LIE_IO_NOMEM && !q && fds()==before);
    }
    fail_create_at=creates+3;fail_join_at=joins+2;
    assert(lie_io_create(&o,&q)==LIE_IO_FAILED && q && snapshot(q).worker_done);
    fail_create_at=fail_join_at=0;assert(lie_io_close(&q)==LIE_IO_OK && !q && fds()==before);
    o.workers=65;size_t bytes;assert(lie_io_storage(&o,&bytes)==LIE_IO_INVALID);
    const unsigned counts[]={1,4,64};
    for(unsigned k=0;k<3;++k) {
        o.workers=counts[k];assert(lie_io_create(&o,&q)==LIE_IO_OK);
        lie_io_state state=snapshot(q);assert(state.workers==counts[k] && state.worker_stack_bytes==counts[k]*LIE_IO_WORKER_STACK_BYTES);
        batch_fixture f={0},*fp=&f;gate_init(&f.g);f.owner=pthread_self();f.hold=1;
        unsigned alloc=allocations,spawn=creates;lie_io_ticket t;
        assert(lie_io_submit(q,run_batch,&fp,sizeof(fp),&t)==LIE_IO_OK);
        unsigned started=0;
        while(started<counts[k]) { readable(f.g.started);uint64_t n;assert(read(f.g.started,&n,8)==8);started+=(unsigned)n; }
        assert(started==counts[k] && snapshot(q).running==1 && snapshot(q).ready==0);
        assert(lie_io_cancel(q,t)==LIE_IO_OK && lie_io_close(&q)==LIE_IO_BUSY);
        gate_open(&f.g);lie_io_result r=take(q);assert(r.status==LIE_OK && r.cancelled);
        for(unsigned i=0;i<64;++i)assert(f.values[i]==1);
        assert(lie_io_release(q,t)==LIE_IO_OK);f.hold=0;f.fail=1;
        assert(lie_io_submit(q,run_batch,&fp,sizeof(fp),&t)==LIE_IO_OK);r=take(q);
        assert(r.status==LIE_BACKEND_FAILED && !strcmp(r.error.message,"item1"));assert(lie_io_release(q,t)==LIE_IO_OK);
        f.fail=0;
        for(unsigned iteration=0;iteration<32;++iteration) {
            assert(lie_io_submit(q,run_batch,&fp,sizeof(fp),&t)==LIE_IO_OK);r=take(q);
            assert(r.status==LIE_OK && !r.cancelled);assert(lie_io_release(q,t)==LIE_IO_OK);
        }
        assert(allocations==alloc && creates==spawn);
        gate_close(&f.g);gate_init(&f.g);f.hold=1;
        assert(lie_io_submit(q,run_batch,&fp,sizeof(fp),&t)==LIE_IO_OK);started=0;
        while(started<counts[k]) { readable(f.g.started);uint64_t n;assert(read(f.g.started,&n,8)==8);started+=(unsigned)n; }
        assert(lie_io_stop(q)==LIE_IO_OK && lie_io_close(&q)==LIE_IO_BUSY);
        gate_open(&f.g);r=take(q);assert(r.status==LIE_OK && r.cancelled);done(q);
        assert(lie_io_close(&q)==LIE_IO_BUSY && lie_io_release(q,t)==LIE_IO_OK);
        if(counts[k]>1) { fail_join_at=joins+2;assert(lie_io_close(&q)==LIE_IO_FAILED && q);fail_join_at=0; }
        assert(lie_io_close(&q)==LIE_IO_OK && !q);gate_close(&f.g);assert(fds()==before);
    }
    puts("Fixed I/O pool: 1/4/64 concurrency, drain/cancel, deterministic failure, reuse and partial creation/join: PASS");
}
static void notified(void) {
    unsigned before=fds();lie_error e;lie_wake *wake=NULL;lie_wake_options wo={10,lie_wake_storage()};
    assert(lie_wake_create(&wo,&wake,&e)==LIE_OK);
    lie_io_options o={2,sizeof(request),SIZE_MAX,4};lie_io *slow=NULL,*direct=NULL;
    assert(lie_io_create_notified(&o,NULL,&slow)==LIE_IO_INVALID && !slow);
    fail_create_at=creates+3;fail_join_at=joins+2;
    assert(lie_io_create_notified(&o,wake,&slow)==LIE_IO_FAILED && slow && lie_io_notice(slow)==wake);
    fail_create_at=fail_join_at=0;assert(lie_io_close(&slow)==LIE_IO_OK && !slow);
    assert(lie_io_create_notified(&o,wake,&slow)==LIE_IO_OK && lie_io_create_notified(&o,wake,&direct)==LIE_IO_OK);
    gate g;gate_init(&g);request a={&g,1,LIE_OK},b={NULL,2,LIE_OK};lie_io_ticket ta,tb;
    assert(lie_io_submit(slow,run,&a,sizeof(a),&ta)==LIE_IO_OK);gate_started(&g);
    struct pollfd fd={lie_wake_fd(wake,LIE_WAKE_NOTICE),POLLIN,0};assert(poll(&fd,1,0)==0);
    assert(lie_io_submit(direct,run,&b,sizeof(b),&tb)==LIE_IO_OK);lie_io_result out;lie_wake_events events;
    for(;;) {
        assert(lie_wake_drain(wake,&events,&e)==LIE_OK);
        lie_io_status r=lie_io_take_ticket(direct,tb,&out);if(r==LIE_IO_OK)break;
        assert(r==LIE_IO_WOULD_BLOCK);readable(fd.fd);
    }
    assert(snapshot(slow).running==1 && ((const request *)out.arguments)->value==102);
    assert(lie_io_release(direct,tb)==LIE_IO_OK && lie_io_stop(direct)==LIE_IO_OK);
    for(;;) { assert(lie_wake_drain(wake,&events,&e)==LIE_OK);if(snapshot(direct).worker_done)break;readable(fd.fd); }
    assert(lie_io_close(&direct)==LIE_IO_OK && snapshot(slow).running==1);
    gate_open(&g);out=take(slow);assert(lie_io_release(slow,ta)==LIE_IO_OK && lie_io_stop(slow)==LIE_IO_OK);
    for(;;) { assert(lie_wake_drain(wake,&events,&e)==LIE_OK);if(snapshot(slow).worker_done)break;readable(fd.fd); }
    assert(lie_io_close(&slow)==LIE_IO_OK);gate_close(&g);assert(lie_wake_close(&wake,&e)==LIE_OK && fds()==before);
    puts("Shared I/O wake: direct progress beside blocked future, publication/retirement, partial rollback and producer lifetime: PASS");
}
int main(void) {
    unsigned before=fds();lie_io *q=NULL;lie_io_options o={2,sizeof(request),SIZE_MAX,0};size_t bytes=0;
    assert(lie_io_storage(&o,&bytes)==LIE_IO_OK);o.memory_budget_bytes=bytes-1;
    unsigned alloc=allocations,spawn=creates;
    assert(lie_io_create(&o,&q)==LIE_IO_WOULD_BLOCK && !q && allocations==alloc && creates==spawn);
    o.memory_budget_bytes=bytes;
    for(fault=1;fault<=5;++fault)assert(lie_io_create(&o,&q)==LIE_IO_NOMEM && !q && fds()==before);
    fault=0;assert(lie_io_create(&o,&q)==LIE_IO_OK && snapshot(q).storage_bytes==bytes);
    gate g;gate_init(&g);request a={&g,7,LIE_OK},b={NULL,8,LIE_OK};lie_io_ticket ta,tb,tc={0};
    assert(lie_io_submit(q,run,&a,sizeof(a),&ta)==LIE_IO_OK);a.value=99;gate_started(&g);
    assert(lie_io_submit(q,run,&b,sizeof(b),&tb)==LIE_IO_OK);
    assert(lie_io_submit(q,run,&b,sizeof(b),&tc)==LIE_IO_WOULD_BLOCK && !tc.owner);
    assert(lie_io_release(q,ta)==LIE_IO_INVALID && lie_io_close(&q)==LIE_IO_BUSY);
    assert(lie_io_cancel(q,(lie_io_ticket){q,tb.generation,tb.slot+9})==LIE_IO_INVALID);
    assert(lie_io_cancel(q,tb)==LIE_IO_OK && lie_io_cancel(q,tb)==LIE_IO_OK);
    foreign f={q,ta};pthread_t t;assert(!pthread_create(&t,NULL,other,&f) && !pthread_join(t,NULL));
    gate_open(&g);lie_io_result ra=take(q),rb=take(q);
    assert(ra.ticket.generation==ta.generation && ra.status==LIE_OK && ra.invoked && ra.cancelled);
    assert(((const request *)ra.arguments)->value==107 && a.value==99 && g.calls==1 && g.cancelled==1);
    assert(rb.ticket.generation==tb.generation && rb.status==LIE_CANCELLED && !rb.invoked && rb.cancelled);
    assert(lie_io_cancel(q,ta)==LIE_IO_BUSY && snapshot(q).borrowed==2);
    assert(lie_io_submit(q,run,&b,sizeof(b),&tc)==LIE_IO_WOULD_BLOCK);
    assert(lie_io_release(q,ta)==LIE_IO_OK && lie_io_release(q,ta)==LIE_IO_INVALID);
    assert(lie_io_submit(q,run,&b,sizeof(b),&tc)==LIE_IO_OK && tc.generation!=ta.generation);
    assert(lie_io_cancel(q,ta)==LIE_IO_INVALID && lie_io_release(q,ta)==LIE_IO_INVALID);
    assert(lie_io_release(q,tb)==LIE_IO_OK);lie_io_result rc=take(q);
    assert(!rc.cancelled && rc.invoked && rc.status==LIE_OK && ((const request *)rc.arguments)->value==108);
    assert(lie_io_stop(q)==LIE_IO_OK);done(q);assert(lie_io_close(&q)==LIE_IO_BUSY);
    assert(!rc.cancelled && ((const request *)rc.arguments)->value==108);assert(lie_io_release(q,tc)==LIE_IO_OK);
    lie_io_state state=snapshot(q);assert(state.submitted==3 && state.invoked==2 && state.completed==3 && state.cancelled==2);
    fault=6;lie_io *saved=q;assert(lie_io_close(&q)==LIE_IO_FAILED && q==saved);fault=0;
    assert(lie_io_close(&q)==LIE_IO_OK && !q && lie_io_close(&q)==LIE_IO_OK);gate_close(&g);

    q=create(2);gate_init(&g);a=(request){&g,1,LIE_BACKEND_FAILED};
    assert(lie_io_submit(q,run,&a,sizeof(a),&ta)==LIE_IO_OK);gate_started(&g);
    assert(lie_io_submit(q,run,&b,sizeof(b),&tb)==LIE_IO_OK);assert(lie_io_stop(q)==LIE_IO_OK);
    assert(lie_io_submit(q,run,&b,sizeof(b),&tc)==LIE_IO_CLOSED && lie_io_close(&q)==LIE_IO_BUSY);
    gate_open(&g);ra=take(q);rb=take(q);done(q);
    assert(ra.invoked && ra.cancelled && ra.status==LIE_BACKEND_FAILED && !strcmp(ra.error.message,"Injected I/O failure"));
    assert(rb.cancelled && !rb.invoked && rb.status==LIE_CANCELLED && g.calls==1);
    assert(lie_io_release(q,ta)==LIE_IO_OK && lie_io_release(q,tb)==LIE_IO_OK && lie_io_close(&q)==LIE_IO_OK);gate_close(&g);

    q=create(2);gate_init(&g);a=(request){&g,13,LIE_OK};b=(request){NULL,14,LIE_OK};
    assert(snapshot(q).argument_bytes==sizeof(request));
    assert(lie_io_submit(q,run,&a,sizeof(a),&ta)==LIE_IO_OK);gate_started(&g);
    assert(lie_io_submit(q,run,&b,sizeof(b),&tb)==LIE_IO_OK);
    assert(lie_io_take_ticket(q,tb,&rb)==LIE_IO_WOULD_BLOCK);gate_open(&g);
    for(;;) { assert(lie_io_drain(q)==LIE_IO_OK);if(snapshot(q).ready==2)break;readable(lie_io_fd(q)); }
    assert(lie_io_take_ticket(q,tb,&rb)==LIE_IO_OK && rb.ticket.generation==tb.generation && ((const request*)rb.arguments)->value==114);
    assert(lie_io_take_ticket(q,tb,&ra)==LIE_IO_BUSY && snapshot(q).ready==1);
    ra=take(q);assert(ra.ticket.generation==ta.generation && ((const request*)ra.arguments)->value==113);
    assert(lie_io_release(q,tb)==LIE_IO_OK && lie_io_take_ticket(q,tb,&rb)==LIE_IO_INVALID);
    assert(lie_io_release(q,ta)==LIE_IO_OK && lie_io_stop(q)==LIE_IO_OK);done(q);assert(lie_io_close(&q)==LIE_IO_OK);gate_close(&g);

    q=create(1);alloc=allocations;spawn=creates;
    for(unsigned i=0;i<2048;++i) {
        b.value=i;b.status=i==3?(lie_status)999:LIE_OK;
        assert(lie_io_submit(q,run,&b,sizeof(b),&tb)==LIE_IO_OK);ra=take(q);
        assert(ra.status==(i==3?LIE_BACKEND_FAILED:LIE_OK) && ((const request *)ra.arguments)->value==i+100);
        assert(lie_io_release(q,tb)==LIE_IO_OK);
    }
    b.status=LIE_OK;assert(lie_io_submit(q,run,&b,sizeof(b),&tb)==LIE_IO_OK);
    for(;;) { assert(lie_io_drain(q)==LIE_IO_OK);if(snapshot(q).ready)break;readable(lie_io_fd(q)); }
    assert(lie_io_cancel(q,tb)==LIE_IO_OK);ra=take(q);assert(ra.cancelled && ra.status==LIE_OK && ra.invoked);
    assert(lie_io_release(q,tb)==LIE_IO_OK && allocations==alloc && creates==spawn);
    assert(lie_io_stop(q)==LIE_IO_OK);done(q);assert(lie_io_take(q,&ra)==LIE_IO_CLOSED && lie_io_close(&q)==LIE_IO_OK);
    pool();notified();assert(fds()==before);puts("Bounded I/O queue, cancellation/loans, FIFO, reuse and six resource failures: PASS (CPU ONLY)");return 0;
}
