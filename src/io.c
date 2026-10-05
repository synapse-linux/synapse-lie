/* SPDX-License-Identifier: MIT */
#include "lie/io.h"
#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <unistd.h>

typedef enum { FREE, QUEUED, RUNNING, READY, BORROWED } state;
struct lie_io_task { atomic_bool cancelled;lie_io *queue;lie_io_batch batch; };
#define IO_WORKERS 64u
#define IO_STACK LIE_IO_WORKER_STACK_BYTES
typedef struct { lie_io *queue;pthread_t thread;uint32_t index; } helper;
typedef struct {
    state state;
    uint64_t generation;
    lie_io_run run;
    size_t bytes;
    lie_io_task task;
    lie_status status;
    lie_error error;
    bool invoked;
    max_align_t arguments[];
} slot;
struct lie_io {
    pthread_mutex_t mutex;
    pthread_cond_t work,batch_work,batch_done;
    pthread_t owner,worker;
    size_t bytes,stride,argument_bytes;
    uint32_t count;
    int fd;
    lie_wake *notice;
    bool stopping,done,helpers_stop,worker_started,worker_joined,batching;
    uint32_t workers,helpers_created,helpers_joined,batch_count,batch_next,batch_busy,batch_failure;
    uint64_t batch_generation;
    lie_io_item batch_run;void *batch_args;lie_status batch_status;lie_error batch_error;
    helper helpers[IO_WORKERS-1];
    uint64_t submitted,invoked,completed,cancelled;
    max_align_t storage[];
};
static slot *at(lie_io *q,uint32_t i) { return (slot *)((unsigned char *)q->storage+(size_t)i*q->stride); }
static size_t stride(size_t n) { size_t a=_Alignof(max_align_t);return sizeof(slot)+(n+a-1)/a*a; }
static bool owner(const lie_io *q) { return pthread_equal(q->owner,pthread_self()); }
static slot *match(lie_io *q,lie_io_ticket t) {
    if(t.owner!=q || t.slot>=q->count || !t.generation)return NULL;
    slot *s=at(q,t.slot);return s->state!=FREE && s->generation==t.generation?s:NULL;
}
/* Under mutex. A failed write indicates a violated borrowed-FD lifetime. */
static void notify(lie_io *q) {
    uint64_t one=1;ssize_t n;
    do { n=write(q->fd,&one,sizeof(one)); } while(n<0 && errno==EINTR);
    if(n!=(ssize_t)sizeof(one) && !(n<0 && errno==EAGAIN))abort();
    if(q->notice)lie_wake_signal(q->notice);
}
static slot *first(lie_io *q,state wanted,uint32_t *index) {
    slot *found=NULL;
    for(uint32_t i=0;i<q->count;++i) {
        slot *s=at(q,i);
        if(s->state==wanted && (!found || s->generation<found->generation)) { found=s;if(index)*index=i; }
    }
    return found;
}
static void cancel(lie_io *q,slot *s) {
    if(!atomic_exchange_explicit(&s->task.cancelled,true,memory_order_acq_rel))++q->cancelled;
}
/* The queue worker and fixed helpers consume a disjoint batch. No queue slot
 * becomes READY before this barrier; cancellation cannot revoke a buffer loan. */
static void batch_items(lie_io *q) {
    for(;;) {
        pthread_mutex_lock(&q->mutex);
        uint32_t i=q->batch_next++;
        pthread_mutex_unlock(&q->mutex);
        if(i>=q->batch_count)return;
        lie_error e={0};lie_status s=q->batch_run(q->batch_args,i,&e);
        e.message[sizeof(e.message)-1]=0;
        if((unsigned)s>(unsigned)LIE_RESOURCE_LIMIT) { s=LIE_BACKEND_FAILED;strcpy(e.message,"Invalid I/O item status"); }
        if(s!=LIE_OK) {
            pthread_mutex_lock(&q->mutex);
            if(i<q->batch_failure) { q->batch_failure=i;q->batch_status=s;q->batch_error=e; }
            pthread_mutex_unlock(&q->mutex);
        }
    }
}
static void *help(void *arg) {
    helper *h=arg;lie_io *q=h->queue;uint64_t seen=0;
    pthread_mutex_lock(&q->mutex);
    for(;;) {
        while(!q->helpers_stop && seen==q->batch_generation)pthread_cond_wait(&q->batch_work,&q->mutex);
        if(q->helpers_stop) { pthread_mutex_unlock(&q->mutex);return NULL; }
        seen=q->batch_generation;
        if(h->index>=q->batch_count-1)continue;
        pthread_mutex_unlock(&q->mutex);batch_items(q);pthread_mutex_lock(&q->mutex);
        if(!--q->batch_busy)pthread_cond_signal(&q->batch_done);
    }
}
static lie_status dispatch(void *context,uint32_t count,lie_io_item run,void *args,lie_error *e) {
    const lie_io_task *task=context;lie_io *q=task->queue;
    if(!count || count>64 || !run || !pthread_equal(q->worker,pthread_self()) || q->batching || q->batch_generation==UINT64_MAX) {
        if(e)strcpy(e->message,"Invalid I/O batch dispatch");
        return LIE_INVALID;
    }
    pthread_mutex_lock(&q->mutex);
    q->batching=true;q->batch_count=count;q->batch_next=0;q->batch_run=run;q->batch_args=args;
    q->batch_status=LIE_OK;q->batch_error=(lie_error){0};q->batch_failure=UINT32_MAX;
    q->batch_busy=(count<q->workers?count:q->workers)-1;++q->batch_generation;
    pthread_cond_broadcast(&q->batch_work);pthread_mutex_unlock(&q->mutex);
    batch_items(q);pthread_mutex_lock(&q->mutex);
    while(q->batch_busy)pthread_cond_wait(&q->batch_done,&q->mutex);
    lie_status result=q->batch_status;if(e)*e=q->batch_error;
    q->batching=false;q->batch_run=NULL;q->batch_args=NULL;
    pthread_mutex_unlock(&q->mutex);return result;
}
static void *work(void *arg) {
    lie_io *q=arg;pthread_mutex_lock(&q->mutex);
    for(;;) {
        slot *s=first(q,QUEUED,NULL);
        if(!s) {
            if(q->stopping) { q->helpers_stop=true;if(q->workers>1)pthread_cond_broadcast(&q->batch_work);q->done=true;notify(q);pthread_mutex_unlock(&q->mutex);return NULL; }
            pthread_cond_wait(&q->work,&q->mutex);continue;
        }
        s->state=RUNNING;s->invoked=!atomic_load_explicit(&s->task.cancelled,memory_order_acquire);
        if(s->invoked)++q->invoked;
        pthread_mutex_unlock(&q->mutex);
        lie_error e={0};lie_status result=LIE_CANCELLED;
        if(s->invoked)result=s->run(&s->task,s->arguments,s->bytes,&e);
        e.message[sizeof(e.message)-1]=0;
        if((unsigned)result>(unsigned)LIE_RESOURCE_LIMIT) {
            result=LIE_BACKEND_FAILED;memset(&e,0,sizeof(e));strcpy(e.message,"Invalid I/O callback status");
        }
        pthread_mutex_lock(&q->mutex);
        s->status=result;s->error=e;s->state=READY;++q->completed;notify(q);
    }
}
lie_io_status lie_io_storage(const lie_io_options *o,size_t *out) {
    if(!o || !out || !o->slots || o->slots>256 || o->argument_bytes>4096 || o->workers>IO_WORKERS)return LIE_IO_INVALID;
    size_t n=stride(o->argument_bytes);
    if(o->slots>(SIZE_MAX-sizeof(lie_io))/n)return LIE_IO_INVALID;
    *out=sizeof(lie_io)+(size_t)o->slots*n;return LIE_IO_OK;
}
static lie_io_status create(const lie_io_options *o,lie_wake *notice,lie_io **out) {
    size_t bytes;
    if(!out || *out || lie_io_storage(o,&bytes)!=LIE_IO_OK)return LIE_IO_INVALID;
    if(bytes>o->memory_budget_bytes)return LIE_IO_WOULD_BLOCK;
    lie_io *q=calloc(1,bytes);if(!q)return LIE_IO_NOMEM;
    q->fd=-1;q->count=o->slots;q->argument_bytes=o->argument_bytes;q->stride=stride(o->argument_bytes);q->bytes=bytes;q->owner=pthread_self();
    q->workers=o->workers?o->workers:1;
    q->notice=notice;
    for(uint32_t i=0;i<q->count;++i) {
        lie_io_task *t=&at(q,i)->task;atomic_init(&t->cancelled,false);t->queue=q;t->batch=(lie_io_batch){t,dispatch};
    }
    if(pthread_mutex_init(&q->mutex,NULL))goto fail;
    if(pthread_cond_init(&q->work,NULL))goto mutex;
    if(q->workers>1) {
        if(pthread_cond_init(&q->batch_work,NULL))goto work;
        if(pthread_cond_init(&q->batch_done,NULL))goto batch_work;
    }
    q->fd=eventfd(0,EFD_CLOEXEC|EFD_NONBLOCK);if(q->fd<0)goto cond;
    pthread_attr_t attr;
    if(pthread_attr_init(&attr))goto fd;
    if(pthread_attr_setstacksize(&attr,IO_STACK))goto attr;
    for(uint32_t i=0;i<q->workers-1;++i) {
        q->helpers[i].queue=q;q->helpers[i].index=i;
        if(pthread_create(&q->helpers[i].thread,&attr,help,&q->helpers[i]))goto threads;
        ++q->helpers_created;
    }
    if(pthread_create(&q->worker,&attr,work,q))goto threads;
    q->worker_started=true;pthread_attr_destroy(&attr);*out=q;return LIE_IO_OK;
threads:
    pthread_mutex_lock(&q->mutex);q->helpers_stop=true;q->stopping=q->done=true;
    if(q->workers>1)pthread_cond_broadcast(&q->batch_work);
    pthread_mutex_unlock(&q->mutex);
    while(q->helpers_joined<q->helpers_created) {
        if(pthread_join(q->helpers[q->helpers_joined].thread,NULL)) {
            /* Never free a helper's queue after a failed join. The caller can
             * close this stopped handle again; no submitted job exists. */
            pthread_attr_destroy(&attr);*out=q;return LIE_IO_FAILED;
        }
        ++q->helpers_joined;
    }
attr: pthread_attr_destroy(&attr);
fd: close(q->fd);
cond: if(q->workers>1)pthread_cond_destroy(&q->batch_done);
batch_work: if(q->workers>1)pthread_cond_destroy(&q->batch_work);
work: pthread_cond_destroy(&q->work);
mutex: pthread_mutex_destroy(&q->mutex);
fail: free(q);return LIE_IO_NOMEM;
}
lie_io_status lie_io_create(const lie_io_options *o,lie_io **out) { return create(o,NULL,out); }
lie_io_status lie_io_create_notified(const lie_io_options *o,lie_wake *notice,lie_io **out) {
    if(!notice)return LIE_IO_INVALID;
    return create(o,notice,out);
}
lie_wake *lie_io_notice(const lie_io *q) { return q?q->notice:NULL; }
lie_io_status lie_io_submit(lie_io *q,lie_io_run run,const void *args,size_t n,lie_io_ticket *out) {
    if(!q || !run || !out || (n && !args) || n>q->argument_bytes)return LIE_IO_INVALID;
    if(!owner(q))return LIE_IO_WRONG_OWNER;
    pthread_mutex_lock(&q->mutex);lie_io_status result=LIE_IO_OK;
    slot *s=first(q,FREE,NULL);
    if(q->stopping)result=LIE_IO_CLOSED;
    else if(!s)result=LIE_IO_WOULD_BLOCK;
    else if(q->submitted==UINT64_MAX)result=LIE_IO_INVALID;
    else {
        if(n)memcpy(s->arguments,args,n);
        s->generation=++q->submitted;s->bytes=n;s->run=run;s->state=QUEUED;s->invoked=false;
        atomic_store_explicit(&s->task.cancelled,false,memory_order_release);
        uint32_t index=(uint32_t)(((unsigned char *)s-(unsigned char *)q->storage)/q->stride);
        *out=(lie_io_ticket){q,s->generation,index};pthread_cond_signal(&q->work);
    }
    pthread_mutex_unlock(&q->mutex);return result;
}
lie_io_status lie_io_take(lie_io *q,lie_io_result *out) {
    if(!q || !out)return LIE_IO_INVALID;
    if(!owner(q))return LIE_IO_WRONG_OWNER;
    pthread_mutex_lock(&q->mutex);uint32_t index=0;slot *s=first(q,READY,&index);
    lie_io_status result=s?LIE_IO_OK:q->done?LIE_IO_CLOSED:LIE_IO_WOULD_BLOCK;
    if(s) {
        s->state=BORROWED;*out=(lie_io_result){.ticket={q,s->generation,index},.status=s->status,.error=s->error,
            .invoked=s->invoked,.cancelled=atomic_load_explicit(&s->task.cancelled,memory_order_acquire),.arguments=s->arguments,.argument_bytes=s->bytes};
    }
    pthread_mutex_unlock(&q->mutex);return result;
}
lie_io_status lie_io_take_ticket(lie_io *q,lie_io_ticket t,lie_io_result *out) {
    if(!q || !out)return LIE_IO_INVALID;
    if(!owner(q))return LIE_IO_WRONG_OWNER;
    pthread_mutex_lock(&q->mutex);slot *s=match(q,t);lie_io_status r=LIE_IO_INVALID;
    if(s) {
        r=s->state==BORROWED?LIE_IO_BUSY:LIE_IO_WOULD_BLOCK;
        if(s->state==READY) {
            s->state=BORROWED;*out=(lie_io_result){.ticket=t,.status=s->status,.error=s->error,.invoked=s->invoked,
                .cancelled=atomic_load_explicit(&s->task.cancelled,memory_order_acquire),.arguments=s->arguments,.argument_bytes=s->bytes};r=LIE_IO_OK;
        }
    }
    pthread_mutex_unlock(&q->mutex);return r;
}
lie_io_status lie_io_release(lie_io *q,lie_io_ticket t) {
    if(!q)return LIE_IO_INVALID;
    if(!owner(q))return LIE_IO_WRONG_OWNER;
    pthread_mutex_lock(&q->mutex);slot *s=match(q,t);lie_io_status r=LIE_IO_INVALID;
    if(s && s->state==BORROWED) { s->state=FREE;r=LIE_IO_OK; }
    pthread_mutex_unlock(&q->mutex);return r;
}
lie_io_status lie_io_cancel(lie_io *q,lie_io_ticket t) {
    if(!q)return LIE_IO_INVALID;
    pthread_mutex_lock(&q->mutex);slot *s=match(q,t);lie_io_status r=LIE_IO_INVALID;
    if(s) { if(s->state==BORROWED)r=LIE_IO_BUSY;else { cancel(q,s);r=LIE_IO_OK; } }
    pthread_mutex_unlock(&q->mutex);return r;
}
lie_io_status lie_io_stop(lie_io *q) {
    if(!q)return LIE_IO_INVALID;
    pthread_mutex_lock(&q->mutex);q->stopping=true;
    for(uint32_t i=0;i<q->count;++i) { slot *s=at(q,i);if(s->state!=FREE && s->state!=BORROWED)cancel(q,s); }
    pthread_cond_signal(&q->work);notify(q);pthread_mutex_unlock(&q->mutex);return LIE_IO_OK;
}
lie_io_status lie_io_snapshot(lie_io *q,lie_io_state *out) {
    if(!q || !out)return LIE_IO_INVALID;
    pthread_mutex_lock(&q->mutex);
    *out=(lie_io_state){.storage_bytes=q->bytes,.argument_bytes=q->argument_bytes,.capacity=q->count,.stopping=q->stopping,.worker_done=q->done,
        .submitted=q->submitted,.invoked=q->invoked,.completed=q->completed,.cancelled=q->cancelled,
        .workers=q->workers,.worker_stack_bytes=(size_t)q->workers*IO_STACK};
    for(uint32_t i=0;i<q->count;++i)switch(at(q,i)->state) {
        case QUEUED:++out->queued;break;case RUNNING:++out->running;break;case READY:++out->ready;break;
        case BORROWED:++out->borrowed;break;case FREE:break;
    }
    pthread_mutex_unlock(&q->mutex);return LIE_IO_OK;
}
int lie_io_task_cancelled(const lie_io_task *task) { return !task || atomic_load_explicit(&task->cancelled,memory_order_acquire); }
const lie_io_batch *lie_io_task_batch(const lie_io_task *task) { return task && task->queue->workers>1?&task->batch:NULL; }
int lie_io_fd(const lie_io *q) { return q?q->fd:-1; }
int lie_io_is_owner(const lie_io *q) { return q && owner(q); }
lie_io_status lie_io_drain(lie_io *q) {
    if(!q)return LIE_IO_INVALID;
    if(!owner(q))return LIE_IO_WRONG_OWNER;
    uint64_t value;ssize_t n;
    do { n=read(q->fd,&value,sizeof(value)); } while(n==(ssize_t)sizeof(value) || (n<0 && errno==EINTR));
    return n<0 && errno==EAGAIN?LIE_IO_OK:LIE_IO_FAILED;
}
lie_io_status lie_io_close(lie_io **handle) {
    if(!handle)return LIE_IO_INVALID;
    lie_io *q=*handle;if(!q)return LIE_IO_OK;
    if(!owner(q))return LIE_IO_WRONG_OWNER;
    pthread_mutex_lock(&q->mutex);bool idle=q->stopping && q->done;
    for(uint32_t i=0;i<q->count;++i)if(at(q,i)->state!=FREE)idle=false;
    pthread_mutex_unlock(&q->mutex);if(!idle)return LIE_IO_BUSY;
    if(q->worker_started && !q->worker_joined) { if(pthread_join(q->worker,NULL))return LIE_IO_FAILED;q->worker_joined=true; }
    while(q->helpers_joined<q->helpers_created) { if(pthread_join(q->helpers[q->helpers_joined].thread,NULL))return LIE_IO_FAILED;++q->helpers_joined; }
    if(q->workers>1) { pthread_cond_destroy(&q->batch_work);pthread_cond_destroy(&q->batch_done); }
    close(q->fd);pthread_cond_destroy(&q->work);pthread_mutex_destroy(&q->mutex);free(q);*handle=NULL;return LIE_IO_OK;
}
