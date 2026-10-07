/* SPDX-License-Identifier: MIT */
/* Completion/notification ownership, not numerical model inference. */
#include "lie/cuda_completion.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <errno.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/timerfd.h>
#include <time.h>
#include <unistd.h>
#ifdef LIE_COMPLETION_STUB
enum { GET,HEAP,NOTICE,TIMER,ARM,EVENT,RECORD,HOST,QUERY,DRAIN,UNEVENT,WRITE,READ,CLOSE,NCALLS };
static unsigned calls[NCALLS],failures[NCALLS],events;static int device,io_errno=EIO,suppressed;
typedef struct { void *dst;const void *src;size_t n;int value;cudaHostFn_t fn; } op;
struct test_stream { op ops[8192];unsigned issued,completed; };
struct test_event { cudaStream_t stream;unsigned target; };
static int reject(unsigned k) { return ++calls[k]==failures[k]; }
void *__real_calloc(size_t,size_t);
void *__wrap_calloc(size_t n,size_t m) { return reject(HEAP)?NULL:__real_calloc(n,m); }
int __real_eventfd(unsigned,int);
int __wrap_eventfd(unsigned v,int f) { if(reject(NOTICE)) { errno=EMFILE;return -1; }return __real_eventfd(v,f); }
int __real_timerfd_create(int,int);
int __wrap_timerfd_create(int c,int f) { if(reject(TIMER)) { errno=EMFILE;return -1; }return __real_timerfd_create(c,f); }
int __real_timerfd_settime(int,int,const struct itimerspec *,struct itimerspec *);
int __wrap_timerfd_settime(int fd,int f,const struct itimerspec *t,struct itimerspec *old) { if(reject(ARM)) { errno=EIO;return -1; }return __real_timerfd_settime(fd,f,t,old); }
ssize_t __real_write(int,const void *,size_t);
ssize_t __wrap_write(int fd,const void *p,size_t n) { if(reject(WRITE)) { errno=io_errno;return -1; }return __real_write(fd,p,n); }
ssize_t __real_read(int,void *,size_t);
ssize_t __wrap_read(int fd,void *p,size_t n) { if(reject(READ)) { errno=io_errno;return -1; }return __real_read(fd,p,n); }
int __real_close(int);
int __wrap_close(int fd) { int r=__real_close(fd);if(reject(CLOSE)) { assert(!r);errno=EIO;return -1; }return r; }
cudaError_t cudaGetDevice(int *p) { if(reject(GET))return cudaErrorUnknown;*p=device;return cudaSuccess; }
const char *cudaGetErrorString(cudaError_t c) { (void)c;return "Injected completion failure"; }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *p,unsigned f) { assert(f==cudaStreamNonBlocking);*p=__real_calloc(1,sizeof(**p));assert(*p);return cudaSuccess; }
static void progress(cudaStream_t s,unsigned through) {
    while(s->completed<through) { op *p=&s->ops[s->completed++];if(p->fn) { if(!suppressed)p->fn(p->dst); }else if(p->src)memcpy(p->dst,p->src,p->n);else memset(p->dst,p->value,p->n); }
}
cudaError_t cudaStreamSynchronize(cudaStream_t s) { if(reject(DRAIN))return cudaErrorUnknown;progress(s,s->issued);return cudaSuccess; }
cudaError_t cudaStreamDestroy(cudaStream_t s) { assert(s->issued==s->completed);free(s);return cudaSuccess; }
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *p,unsigned f) { assert(f==cudaEventDisableTiming);if(reject(EVENT))return cudaErrorUnknown;*p=__real_calloc(1,sizeof(**p));assert(*p);++events;return cudaSuccess; }
cudaError_t cudaEventRecord(cudaEvent_t e,cudaStream_t s) { if(reject(RECORD))return cudaErrorUnknown;e->stream=s;e->target=s->issued;return cudaSuccess; }
cudaError_t cudaEventQuery(cudaEvent_t e) { if(reject(QUERY))return cudaErrorUnknown;assert(e->stream);return e->stream->completed>=e->target?cudaSuccess:cudaErrorNotReady; }
cudaError_t cudaEventDestroy(cudaEvent_t e) { if(reject(UNEVENT))return cudaErrorUnknown;free(e);--events;return cudaSuccess; }
cudaError_t cudaLaunchHostFunc(cudaStream_t s,cudaHostFn_t fn,void *p) { if(reject(HOST))return cudaErrorUnknown;assert(s->issued<8192);s->ops[s->issued++]=(op){.dst=p,.fn=fn};return cudaSuccess; }
cudaError_t cudaMalloc(void **p,size_t n) { *p=malloc(n);assert(*p);return cudaSuccess; }
cudaError_t cudaMallocHost(void **p,size_t n) { return cudaMalloc(p,n); }
cudaError_t cudaFree(void *p) { free(p);return cudaSuccess; }
cudaError_t cudaFreeHost(void *p) { return cudaFree(p); }
cudaError_t cudaMemcpyAsync(void *d,const void *p,size_t n,int kind,cudaStream_t s) { assert(kind==cudaMemcpyDeviceToHost && s->issued<8192);s->ops[s->issued++]=(op){.dst=d,.src=p,.n=n};return cudaSuccess; }
cudaError_t cudaMemsetAsync(void *d,int v,size_t n,cudaStream_t s) { assert(s->issued<8192);s->ops[s->issued++]=(op){.dst=d,.n=n,.value=v};return cudaSuccess; }
static void reset(void) { assert(!events);memset(calls,0,sizeof(calls));memset(failures,0,sizeof(failures));device=suppressed=0;io_errno=EIO; }
#else
static atomic_int gate_release,gate_entered;
static void gate(void *p) { (void)p;atomic_store(&gate_entered,1);while(!atomic_load(&gate_release)) { struct timespec t={0,1000000};nanosleep(&t,NULL); } }
#endif
#define CUDA(x) do { cudaError_t ce=(x);if(ce!=cudaSuccess)fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(ce));assert(ce==cudaSuccess); } while(0)
static lie_error error;
static const lie_wake_options options={2,4096};
static void ok(lie_status s) { if(s!=LIE_OK)fprintf(stderr,"LIE: %s\n",error.message);assert(s==LIE_OK); }
static lie_cuda_completion *create(cudaStream_t s) { lie_cuda_completion *c=NULL;ok(lie_cuda_completion_create(s,&options,&c,&error));return c; }
static lie_cuda_completion_state state(lie_cuda_completion *c) { lie_cuda_completion_state out;ok(lie_cuda_completion_snapshot(c,&out,&error));return out; }
static void wait_fd(lie_cuda_completion *c,unsigned kind) {
    struct pollfd f={lie_cuda_completion_fd(c,kind),POLLIN,0};int n;do { n=poll(&f,1,5000); } while(n<0 && errno==EINTR);assert(n==1 && (f.revents&POLLIN));
}
static void await(lie_cuda_completion *c,lie_cuda_completion_ticket t) {
    for(;;) {
        struct pollfd f[2]={{lie_cuda_completion_fd(c,0),POLLIN,0},{lie_cuda_completion_fd(c,1),POLLIN,0}};
        int n;do { n=poll(f,2,5000); } while(n<0 && errno==EINTR);assert(n>0);
        uint32_t done=0;ok(lie_cuda_completion_observe(c,t,&done,&error));if(done)return;
    }
}
static void *peer(void *p) { lie_cuda_completion *c=p;lie_cuda_completion_state v;void *queue=(void *)1;
    assert(lie_cuda_completion_stream(c,&queue,NULL)==LIE_WRONG_OWNER && queue==(void *)1);
    assert(lie_cuda_completion_snapshot(c,&v,NULL)==LIE_WRONG_OWNER);assert(lie_cuda_completion_close(&c,NULL)==LIE_WRONG_OWNER);return NULL; }
typedef struct { lie_wake *wake; } signal_test;
static void *signal_peer(void *p) {
    signal_test *t=p;lie_wake *copy=t->wake;
    assert(lie_wake_arm(copy,1,NULL)==LIE_WRONG_OWNER && lie_wake_close(&copy,NULL)==LIE_WRONG_OWNER);
    for(unsigned i=0;i<10000;++i)lie_wake_signal(t->wake);
    return NULL;
}
static void concurrent_notices(void) {
    lie_wake *w=NULL;ok(lie_wake_create(&options,&w,&error));signal_test t={.wake=w};
    pthread_t worker;assert(!pthread_create(&worker,NULL,signal_peer,&t));uint64_t total=0;
    while(total<10000) {
        struct pollfd fd={lie_wake_fd(w,LIE_WAKE_NOTICE),POLLIN,0};int n;do { n=poll(&fd,1,5000); } while(n<0 && errno==EINTR);assert(n==1);
        lie_wake_events ev;ok(lie_wake_drain(w,&ev,&error));total+=ev.notifications;assert(!ev.watchdog_ticks);
    }
    assert(!pthread_join(worker,NULL) && total==10000);ok(lie_wake_close(&w,&error));
    puts("Concurrent reactor notices: 10000 signals accounted, callback joined before close: PASS");
}
static void lifecycle(cudaStream_t s,void *device_buffer,unsigned char *host) {
    lie_cuda_completion *c=NULL;lie_wake_options small=options;small.memory_budget_bytes=lie_cuda_completion_storage()-1;
    assert(lie_cuda_completion_create(s,&small,&c,&error)==LIE_RESOURCE_LIMIT && !c);
    c=create(s);void *queue=NULL;ok(lie_cuda_completion_stream(c,&queue,&error));assert(queue==(void *)s);
    assert(lie_cuda_completion_stream(c,NULL,&error)==LIE_INVALID);
    pthread_t t;assert(!pthread_create(&t,NULL,peer,c) && !pthread_join(t,NULL));
    lie_cuda_completion_ticket old={0};
    for(unsigned i=0;i<32;++i) {
#ifndef LIE_COMPLETION_STUB
        if(!i) { atomic_store(&gate_release,0);atomic_store(&gate_entered,0);CUDA(cudaLaunchHostFunc(s,gate,NULL)); }
#endif
        CUDA(cudaMemsetAsync(device_buffer,(int)i+1,32,s));CUDA(cudaMemcpyAsync(host,device_buffer,32,cudaMemcpyDeviceToHost,s));
        lie_cuda_completion_ticket ticket;ok(lie_cuda_completion_arm(c,&ticket,&error));assert(ticket.generation>old.generation);
        assert(lie_cuda_completion_close(&c,&error)==LIE_INVALID && c);
        if(i) { uint32_t done;assert(lie_cuda_completion_observe(c,old,&done,&error)==LIE_INVALID); }
        if(!i) {
            wait_fd(c,LIE_WAKE_WATCHDOG);uint32_t done=1;ok(lie_cuda_completion_observe(c,ticket,&done,&error));assert(!done && state(c).watchdog_ticks);
            assert(lie_cuda_completion_retire(c,ticket,&error)==LIE_INVALID);
#ifndef LIE_COMPLETION_STUB
            atomic_store(&gate_release,1);
#endif
        }
#ifdef LIE_COMPLETION_STUB
        progress(s,s->issued);
#endif
        await(c,ticket);for(unsigned j=0;j<32;++j)assert(host[j]==i+1);
        assert(state(c).phase==LIE_CUDA_COMPLETION_READY && state(c).completed==i+1);
        assert(lie_cuda_completion_close(&c,&error)==LIE_INVALID);ok(lie_cuda_completion_retire(c,ticket,&error));old=ticket;
    }
    lie_cuda_completion_state st=state(c);assert(st.notifications && st.watchdog_ticks && st.completed==32);
    ok(lie_cuda_completion_close(&c,&error));assert(!c);
    printf("Completion: 32 generations, notice and watchdog paths, immutable copied bytes, stale-ticket/owner/early-retirement checks: PASS\n");
}
#ifdef LIE_COMPLETION_STUB
static void late_notices(cudaStream_t s,void *d) {
    reset();lie_cuda_completion *c=create(s);lie_cuda_completion_ticket a,b;uint32_t done;
    CUDA(cudaMemsetAsync(d,1,32,s));ok(lie_cuda_completion_arm(c,&a,&error));progress(s,s->issued-1);
    ok(lie_cuda_completion_observe(c,a,&done,&error));assert(done);ok(lie_cuda_completion_retire(c,a,&error));
    /* Previous callback still owns the wake object after numerical completion.
     * It may signal a later generation, but cannot complete its CUDA event. */
    unsigned callback=s->completed+1;CUDA(cudaMemsetAsync(d,2,32,s));ok(lie_cuda_completion_arm(c,&b,&error));progress(s,callback);
    wait_fd(c,LIE_WAKE_NOTICE);ok(lie_cuda_completion_observe(c,b,&done,&error));assert(!done);
    progress(s,s->issued-1);ok(lie_cuda_completion_observe(c,b,&done,&error));assert(done);ok(lie_cuda_completion_retire(c,b,&error));
    assert(s->completed<s->issued);ok(lie_cuda_completion_close(&c,&error));assert(s->completed==s->issued);reset();
}
static void cleanup(lie_cuda_completion **c) { memset(failures,0,sizeof(failures));if(*c)ok(lie_cuda_completion_close(c,&error));assert(!events); }
static unsigned faults(cudaStream_t s,void *d) {
    reset();unsigned tested=0;lie_cuda_completion *c=NULL;
    for(unsigned kind=GET;kind<=EVENT;++kind)for(unsigned at=1;at<=(kind==HEAP?2u:1u);++at) {
        if(kind==ARM)continue;
        failures[kind]=at;assert(lie_cuda_completion_create(s,&options,&c,&error)!=LIE_OK);cleanup(&c);reset();++tested;
    }
    for(unsigned kind=ARM;kind<=HOST;++kind) {
        if(kind==EVENT)continue;
        c=create(s);CUDA(cudaMemsetAsync(d,1,32,s));failures[kind]=calls[kind]+1;lie_cuda_completion_ticket t;
        assert(lie_cuda_completion_arm(c,&t,&error)==LIE_BACKEND_FAILED && state(c).phase==LIE_CUDA_COMPLETION_FAILED);cleanup(&c);reset();++tested;
    }
    for(unsigned which=0;which<4;++which) {
        c=create(s);CUDA(cudaMemsetAsync(d,1,32,s));lie_cuda_completion_ticket t;ok(lie_cuda_completion_arm(c,&t,&error));
        if(which==0) { suppressed=1;progress(s,s->issued);wait_fd(c,LIE_WAKE_WATCHDOG);failures[QUERY]=calls[QUERY]+1; }
        else { if(which==1)failures[WRITE]=calls[WRITE]+1;progress(s,s->issued);if(which==2)failures[READ]=calls[READ]+1;if(which==3)failures[ARM]=calls[ARM]+1; }
        uint32_t done=1;assert(lie_cuda_completion_observe(c,t,&done,&error)==LIE_BACKEND_FAILED && !done);cleanup(&c);reset();++tested;
    }
    for(unsigned kind=DRAIN;kind<=CLOSE;++kind) {
        if(kind==WRITE || kind==READ)continue;
        c=create(s);failures[kind]=calls[kind]+1;assert(lie_cuda_completion_close(&c,&error)==LIE_BACKEND_FAILED && c);cleanup(&c);reset();++tested;
    }
    for(unsigned k=0;k<3;++k) {
        c=create(s);lie_cuda_completion_ticket t;ok(lie_cuda_completion_arm(c,&t,&error));
        io_errno=k==1?EAGAIN:EINTR;failures[k==2?READ:WRITE]=calls[k==2?READ:WRITE]+1;progress(s,s->issued);
        if(k==1)wait_fd(c,LIE_WAKE_WATCHDOG);
        uint32_t done;ok(lie_cuda_completion_observe(c,t,&done,&error));assert(done);ok(lie_cuda_completion_retire(c,t,&error));cleanup(&c);reset();++tested;
    }
    c=create(s);device=1;assert(lie_cuda_completion_close(&c,&error)==LIE_WRONG_OWNER && c);device=0;cleanup(&c);reset();
    return tested;
}
#endif
int main(void) {
    concurrent_notices();
    cudaStream_t stream=NULL;void *d=NULL;unsigned char *host=NULL;
    CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));CUDA(cudaMalloc(&d,32));CUDA(cudaMallocHost((void**)&host,32));
    lifecycle(stream,d,host);
#ifdef LIE_COMPLETION_STUB
    late_notices(stream,d);unsigned n=faults(stream,d);printf("Completion failure/notification boundaries: %u PASS (CPU STUB ONLY)\n",n);
#else
    puts("CUDA completion notifications: PASS (GPU BYTE FIXTURE, NOT INFERENCE)");
#endif
    CUDA(cudaFreeHost(host));CUDA(cudaFree(d));CUDA(cudaStreamDestroy(stream));return 0;
}
