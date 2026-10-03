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
struct lie_io_task { atomic_bool cancelled; };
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
    pthread_cond_t work;
    pthread_t owner,worker;
    size_t bytes,stride,argument_bytes;
    uint32_t count;
    int fd;
    bool stopping,done;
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
static void *work(void *arg) {
    lie_io *q=arg;pthread_mutex_lock(&q->mutex);
    for(;;) {
        slot *s=first(q,QUEUED,NULL);
        if(!s) {
            if(q->stopping) { q->done=true;notify(q);pthread_mutex_unlock(&q->mutex);return NULL; }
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
    if(!o || !out || !o->slots || o->slots>256 || o->argument_bytes>4096)return LIE_IO_INVALID;
    size_t n=stride(o->argument_bytes);
    if(o->slots>(SIZE_MAX-sizeof(lie_io))/n)return LIE_IO_INVALID;
    *out=sizeof(lie_io)+(size_t)o->slots*n;return LIE_IO_OK;
}
lie_io_status lie_io_create(const lie_io_options *o,lie_io **out) {
    size_t bytes;
    if(!out || *out || lie_io_storage(o,&bytes)!=LIE_IO_OK)return LIE_IO_INVALID;
    if(bytes>o->memory_budget_bytes)return LIE_IO_WOULD_BLOCK;
    lie_io *q=calloc(1,bytes);if(!q)return LIE_IO_NOMEM;
    q->fd=-1;q->count=o->slots;q->argument_bytes=o->argument_bytes;q->stride=stride(o->argument_bytes);q->bytes=bytes;q->owner=pthread_self();
    for(uint32_t i=0;i<q->count;++i)atomic_init(&at(q,i)->task.cancelled,false);
    if(pthread_mutex_init(&q->mutex,NULL))goto fail;
    if(pthread_cond_init(&q->work,NULL))goto mutex;
    q->fd=eventfd(0,EFD_CLOEXEC|EFD_NONBLOCK);if(q->fd<0)goto cond;
    if(pthread_create(&q->worker,NULL,work,q))goto fd;
    *out=q;return LIE_IO_OK;
fd: close(q->fd);
cond: pthread_cond_destroy(&q->work);
mutex: pthread_mutex_destroy(&q->mutex);
fail: free(q);return LIE_IO_NOMEM;
}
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
        .submitted=q->submitted,.invoked=q->invoked,.completed=q->completed,.cancelled=q->cancelled};
    for(uint32_t i=0;i<q->count;++i)switch(at(q,i)->state) {
        case QUEUED:++out->queued;break;case RUNNING:++out->running;break;case READY:++out->ready;break;
        case BORROWED:++out->borrowed;break;case FREE:break;
    }
    pthread_mutex_unlock(&q->mutex);return LIE_IO_OK;
}
int lie_io_task_cancelled(const lie_io_task *task) { return !task || atomic_load_explicit(&task->cancelled,memory_order_acquire); }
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
    if(pthread_join(q->worker,NULL))return LIE_IO_FAILED;
    close(q->fd);pthread_cond_destroy(&q->work);pthread_mutex_destroy(&q->mutex);free(q);*handle=NULL;return LIE_IO_OK;
}
