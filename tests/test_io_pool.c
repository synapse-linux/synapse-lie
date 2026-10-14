/* SPDX-License-Identifier: MIT */
/* HOST worker/loan controls, never model forward. */
#include "lie/io_pool.h"
#include "lie/io.h"
#include <assert.h>
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <unistd.h>
static lie_error error;
static atomic_uint creates,allocations;static atomic_uint fail_create_at;
static unsigned fail_join;static int creation_failed=-1;
void *__real_calloc(size_t,size_t);
void *__wrap_calloc(size_t n,size_t m) { atomic_fetch_add(&allocations,1);return __real_calloc(n,m); }
int __real_pthread_create(pthread_t *,const pthread_attr_t *,void *(*)(void *),void *);
int __wrap_pthread_create(pthread_t *t,const pthread_attr_t *a,void *(*f)(void *),void *arg) {
    unsigned at=atomic_fetch_add(&creates,1)+1;
    if(at==atomic_load(&fail_create_at)) { if(creation_failed>=0) { uint64_t one=1;assert(write(creation_failed,&one,8)==8); }return EAGAIN; }
    return __real_pthread_create(t,a,f,arg);
}
int __real_pthread_join(pthread_t,void **);
int __wrap_pthread_join(pthread_t t,void **out) { if(fail_join) { fail_join=0;return EDEADLK; }return __real_pthread_join(t,out); }
static void ok(lie_status r) { if(r!=LIE_OK)fprintf(stderr,"Pool: %s (%u)\n",error.message,(unsigned)r);assert(r==LIE_OK); }
static void readable(int fd) { struct pollfd f={fd,POLLIN,0};int r;do { r=poll(&f,1,5000); }while(r<0 && errno==EINTR);assert(r==1 && (f.revents&POLLIN)); }
static void drain(lie_wake *wake) { lie_wake_events events;ok(lie_wake_drain(wake,&events,&error)); }
static lie_io_pool_state snapshot(lie_io_pool *pool) { lie_io_pool_state out;ok(lie_io_pool_snapshot(pool,&out,&error));return out; }
typedef struct {
    lie_io_pool *pool;pthread_t creator;pthread_mutex_t mutex;pthread_cond_t changed;
    uint32_t open,running,peak,count;int started;unsigned values[2][257],failure;
} fixture;
typedef struct { fixture *f;uint32_t bank; } request;
static lie_status item(void *context,uint32_t index,lie_error *e) {
    request *r=context;fixture *f=r->f;
    assert(index<f->count && !pthread_equal(f->creator,pthread_self()));
    const lie_io_batch *batch=lie_io_pool_batch(f->pool);
    assert(batch->run(batch->context,1,item,context,e)==LIE_INVALID);
    assert(!pthread_mutex_lock(&f->mutex));++f->running;if(f->peak<f->running)f->peak=f->running;
    if(!f->open) { uint64_t one=1;assert(write(f->started,&one,8)==8);while(!f->open)assert(!pthread_cond_wait(&f->changed,&f->mutex)); }
    ++f->values[r->bank][index];--f->running;assert(!pthread_mutex_unlock(&f->mutex));
    if(f->failure && (index==1 || index==3)) { snprintf(e->message,sizeof(e->message),"item%u",index);return LIE_BACKEND_FAILED; }
    return LIE_OK;
}
static lie_status run(const lie_io_task *task,void *args,size_t bytes,lie_error *e) {
    (void)task;assert(bytes==sizeof(request));request *r=args;const lie_io_batch *p=lie_io_pool_batch(r->f->pool);
    return p->run(p->context,r->f->count,item,r,e);
}
static lie_io *queue(lie_wake *wake) { lie_io *q=NULL;lie_io_options o={1,sizeof(request),SIZE_MAX,1};assert(lie_io_create_notified(&o,wake,&q)==LIE_IO_OK);return q; }
static lie_io_result result(lie_io *q,lie_io_ticket t,lie_wake *wake) {
    for(;;) { drain(wake);lie_io_result out;lie_io_status r=lie_io_take_ticket(q,t,&out);if(r==LIE_IO_OK)return out;assert(r==LIE_IO_WOULD_BLOCK);readable(lie_wake_fd(wake,LIE_WAKE_NOTICE)); }
}
static void open_gate(fixture *f) { assert(!pthread_mutex_lock(&f->mutex));f->open=1;assert(!pthread_cond_broadcast(&f->changed));assert(!pthread_mutex_unlock(&f->mutex)); }
static void finish_queue(lie_io **q,lie_wake *wake) {
    assert(lie_io_stop(*q)==LIE_IO_OK);
    for(;;) { drain(wake);lie_io_state state;assert(lie_io_snapshot(*q,&state)==LIE_IO_OK);if(state.worker_done)break;readable(lie_wake_fd(wake,LIE_WAKE_NOTICE)); }
    assert(lie_io_close(q)==LIE_IO_OK);
}
static void finish_pool(lie_io_pool **p,lie_wake *wake) {
    while(*p) {
        drain(wake);lie_status r=lie_io_pool_close(p,&error);if(r==LIE_OK)break;
        assert(r==LIE_INVALID || r==LIE_BACKEND_FAILED);
        if(snapshot(*p).threads_done!=snapshot(*p).threads_started)readable(lie_wake_fd(wake,LIE_WAKE_NOTICE));
    }
}
static void control(uint32_t workers,uint32_t fault,uint32_t count) {
    lie_wake *wake=NULL;lie_wake_options wo={10,lie_wake_storage()};ok(lie_wake_create(&wo,&wake,&error));
    lie_io *future=queue(wake),*direct=queue(wake);lie_io_pool_options o={workers,SIZE_MAX};size_t bytes;
    ok(lie_io_pool_plan_sized(&o,count,&bytes,&error));if(count==64) { size_t legacy;ok(lie_io_pool_plan(&o,&legacy,&error));assert(legacy==bytes); }
    unsigned before_creates=atomic_load(&creates),before_allocations=atomic_load(&allocations);lie_io_pool *p=NULL;o.memory_budget_bytes=bytes-1;
    assert(lie_io_pool_create_sized(&o,count,wake,&p,&error)==LIE_RESOURCE_LIMIT && !p && atomic_load(&creates)==before_creates && atomic_load(&allocations)==before_allocations);
    o.memory_budget_bytes=bytes;ok(count==64?lie_io_pool_create(&o,wake,&p,&error):lie_io_pool_create_sized(&o,count,wake,&p,&error));assert(!snapshot(p).threads_started && snapshot(p).storage_bytes==bytes && snapshot(p).worker_stack_bytes==(uint64_t)(workers-1)*LIE_IO_WORKER_STACK_BYTES);
    const lie_io_batch *batch=lie_io_pool_batch(p);assert(batch && batch->run(batch->context,1,item,NULL,&error)==LIE_WRONG_OWNER && !snapshot(p).threads_started);
    fixture f={.pool=p,.creator=pthread_self(),.count=count};assert(!pthread_mutex_init(&f.mutex,NULL) && !pthread_cond_init(&f.changed,NULL));f.started=eventfd(0,EFD_NONBLOCK|EFD_CLOEXEC);assert(f.started>=0);
    request a={&f,0},b={&f,1};lie_io_ticket ta,tb;before_allocations=atomic_load(&allocations);
    if(fault) {
        creation_failed=eventfd(0,EFD_NONBLOCK|EFD_CLOEXEC);assert(creation_failed>=0);atomic_store(&fail_create_at,atomic_load(&creates)+2);
        assert(lie_io_submit(future,run,&a,sizeof(a),&ta)==LIE_IO_OK);readable(creation_failed);
        lie_io_pool_state s=snapshot(p);assert(s.failed && s.threads_started==1 && !s.active_batches);
        lie_io_result out=result(future,ta,wake);assert(out.status==LIE_BACKEND_FAILED && out.invoked);
        assert(lie_io_release(future,ta)==LIE_IO_OK);atomic_store(&fail_create_at,0);close(creation_failed);creation_failed=-1;
        for(uint32_t i=0;i<count;++i)assert(!f.values[0][i]);
    } else {
        assert(lie_io_submit(future,run,&a,sizeof(a),&ta)==LIE_IO_OK && lie_io_submit(direct,run,&b,sizeof(b),&tb)==LIE_IO_OK);
        uint32_t started=0;while(started<workers) { readable(f.started);uint64_t count;assert(read(f.started,&count,8)==8);started+=(uint32_t)count; }
        assert(started==workers);
        uint32_t attempts=0;while(snapshot(p).active_batches<2 && attempts++<5000)assert(poll(NULL,0,1)==0);
        lie_io_pool_state s=snapshot(p);assert(s.active_batches==2 && s.running==workers && s.threads_started==workers-1);
        assert(!pthread_mutex_lock(&f.mutex));assert(f.peak==workers);assert(!pthread_mutex_unlock(&f.mutex));
        assert(lie_io_pool_close(&p,&error)==LIE_INVALID && !snapshot(p).stopping);
        open_gate(&f);lie_io_result first=result(future,ta,wake),second=result(direct,tb,wake);assert(first.status==LIE_OK && second.status==LIE_OK);
        assert(lie_io_release(future,ta)==LIE_IO_OK && lie_io_release(direct,tb)==LIE_IO_OK);
        for(uint32_t i=0;i<count;++i)assert(f.values[0][i]==1 && f.values[1][i]==1);
        unsigned spawned=atomic_load(&creates);f.failure=1;
        assert(lie_io_submit(direct,run,&b,sizeof(b),&tb)==LIE_IO_OK);second=result(direct,tb,wake);assert(second.status==LIE_BACKEND_FAILED && (!strcmp(second.error.message,"item1") || !strcmp(second.error.message,"item3")));assert(lie_io_release(direct,tb)==LIE_IO_OK);
        f.failure=0;assert(lie_io_submit(future,run,&a,sizeof(a),&ta)==LIE_IO_OK);first=result(future,ta,wake);assert(first.status==LIE_OK && lie_io_release(future,ta)==LIE_IO_OK);
        assert(atomic_load(&creates)==spawned && f.peak<=workers);
    }
    assert(atomic_load(&allocations)==before_allocations);finish_queue(&future,wake);finish_queue(&direct,wake);
    ok(lie_io_pool_stop(p,&error));
    for(;;) { drain(wake);lie_io_pool_state s=snapshot(p);if(s.threads_done==s.threads_started)break;readable(lie_wake_fd(wake,LIE_WAKE_NOTICE)); }
    if(workers==1) { ok(lie_io_pool_close(&p,&error));assert(!p); }
    else { fail_join=1;assert(lie_io_pool_close(&p,&error)==LIE_BACKEND_FAILED && p);finish_pool(&p,wake); }
    close(f.started);assert(!pthread_cond_destroy(&f.changed) && !pthread_mutex_destroy(&f.mutex));ok(lie_wake_close(&wake,&error));
}
int main(void) {
    control(1,0,64);control(4,0,64);control(16,0,64);control(4,1,64);control(16,0,257);control(4,1,257);
    puts("Shared lazy gather pool: two callers share1/4/16 workers and64/257 full-batch jobs, ordered failure, reuse and retirement PASS (HOST ONLY)");return 0;
}
