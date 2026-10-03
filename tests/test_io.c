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
static unsigned allocations,creates,fault;
void *__real_calloc(size_t,size_t);
void *__wrap_calloc(size_t n,size_t m) { ++allocations;return fault==1?NULL:__real_calloc(n,m); }
int __real_pthread_mutex_init(pthread_mutex_t *,const pthread_mutexattr_t *);
int __wrap_pthread_mutex_init(pthread_mutex_t *p,const pthread_mutexattr_t *a) { return fault==2?ENOMEM:__real_pthread_mutex_init(p,a); }
int __real_pthread_cond_init(pthread_cond_t *,const pthread_condattr_t *);
int __wrap_pthread_cond_init(pthread_cond_t *p,const pthread_condattr_t *a) { return fault==3?ENOMEM:__real_pthread_cond_init(p,a); }
int __real_eventfd(unsigned,int);
int __wrap_eventfd(unsigned v,int flags) { if(fault==4) { errno=EMFILE;return -1; }return __real_eventfd(v,flags); }
int __real_pthread_create(pthread_t *,const pthread_attr_t *,void *(*)(void *),void *);
int __wrap_pthread_create(pthread_t *t,const pthread_attr_t *a,void *(*f)(void *),void *p) { ++creates;return fault==5?EAGAIN:__real_pthread_create(t,a,f,p); }
int __real_pthread_join(pthread_t,void **);
int __wrap_pthread_join(pthread_t t,void **p) { return fault==6?EDEADLK:__real_pthread_join(t,p); }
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
    lie_io *q=NULL;lie_io_options o={slots,sizeof(request),SIZE_MAX};assert(lie_io_create(&o,&q)==LIE_IO_OK);return q;
}
int main(void) {
    unsigned before=fds();lie_io *q=NULL;lie_io_options o={2,sizeof(request),SIZE_MAX};size_t bytes=0;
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
    assert(fds()==before);puts("Bounded I/O queue, cancellation/loans, FIFO, reuse and six resource failures: PASS (CPU ONLY)");return 0;
}
