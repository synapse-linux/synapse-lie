/* SPDX-License-Identifier: MIT */
#include "lie/io_pool.h"
#include "lie/io.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { WORKERS=64, BATCHES=2, ITEMS=64 };
typedef struct { lie_status status;lie_error error; } item_result;
typedef struct {
    lie_io_item run;void *context;uint32_t count,done,active;
    uint32_t aborted;item_result first_error;
    item_result *results;
} batch;
typedef struct { uint32_t batch,item; } job;
struct lie_io_pool {
    pthread_t owner,threads[WORKERS];pthread_attr_t attr;
    pthread_mutex_t mutex;pthread_cond_t work,changed;
    lie_wake *notice;lie_io_batch provider;batch batches[BATCHES];job *jobs;
    size_t storage_bytes;uint32_t max_items,queue_capacity;
    uint32_t workers,started,done,joined,head,queued,running,active,stopping,failed;
    unsigned char storage[];
};
static _Thread_local lie_io_pool *executing;
static lie_status fail(lie_error *e,lie_status r,const char *s) { if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r; }
static item_result invoke(lie_io_item run,void *arg,uint32_t index) {
    item_result result={0};
    result.status=run(arg,index,&result.error);
    result.error.message[sizeof(result.error.message)-1]=0;
    if((unsigned)result.status>(unsigned)LIE_RESOURCE_LIMIT) {
        result.status=LIE_BACKEND_FAILED;
        fail(&result.error,result.status,"Invalid shared gather item status");
    }
    return result;
}
/* Every batch participant, including its caller, claims from the same FIFO.
 * The callback body is one read run; after it returns the participant can
 * claim another run, matching the upstream caller-plus-helper work loop. */
static int claim_locked(lie_io_pool *p,job *out,lie_io_item *run,void **arg) {
    while(p->queued) {
        if(p->running>=p->workers)return 0;
        *out=p->jobs[p->head];p->head=(p->head+1)%p->queue_capacity;--p->queued;
        batch *b=&p->batches[out->batch];
        if(b->aborted) { ++b->done;continue; }
        ++p->running;*run=b->run;*arg=b->context;return 1;
    }
    return 0;
}
static void execute(lie_io_pool *p,job j,lie_io_item run,void *arg) {
    item_result result=invoke(run,arg,j.item);
    pthread_mutex_lock(&p->mutex);batch *b=&p->batches[j.batch];b->results[j.item]=result;
    if(result.status!=LIE_OK && !b->aborted) { b->aborted=1;b->first_error=result; }
    ++b->done;--p->running;
    pthread_cond_broadcast(&p->changed);pthread_mutex_unlock(&p->mutex);
}
static lie_status owner(lie_io_pool *p,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing shared I/O gather pool");
    return pthread_equal(p->owner,pthread_self())?LIE_OK:fail(e,LIE_WRONG_OWNER,"I/O gather pool belongs to another creator");
}
static void *work(void *context) {
    lie_io_pool *p=context;executing=p;pthread_mutex_lock(&p->mutex);
    for(;;) {
        if(!p->queued) {
            if(p->stopping) {
                ++p->done;lie_wake_signal(p->notice);pthread_mutex_unlock(&p->mutex);executing=NULL;return NULL;
            }
            pthread_cond_wait(&p->work,&p->mutex);continue;
        }
        while(p->queued && p->running>=p->workers)pthread_cond_wait(&p->changed,&p->mutex);
        if(!p->queued)continue;
        job j;lie_io_item run;void *arg;
        if(!claim_locked(p,&j,&run,&arg))continue;
        pthread_mutex_unlock(&p->mutex);execute(p,j,run,arg);pthread_mutex_lock(&p->mutex);
    }
}
static lie_status dispatch(void *context,uint32_t count,lie_io_item run,void *arg,lie_error *e) {
    lie_io_pool *p=context;
    if(!p || !run || !count || count>p->max_items)return fail(e,LIE_INVALID,"Invalid shared I/O gather batch");
    if(pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Gather batch cannot block its inference creator");
    if(executing==p)return fail(e,LIE_INVALID,"Recursive shared I/O gather batch");
    pthread_mutex_lock(&p->mutex);
    if(p->stopping || p->failed) { pthread_mutex_unlock(&p->mutex);return fail(e,LIE_BACKEND_FAILED,"Shared I/O gather pool is stopped"); }
    uint32_t index=0;while(index<BATCHES && p->batches[index].active)++index;
    if(index==BATCHES) { pthread_mutex_unlock(&p->mutex);return fail(e,LIE_RESOURCE_LIMIT,"Shared I/O gather batch slots are occupied"); }
    /* TensorFold grows the helper set before publishing a read batch. Keep
     * these workers behind the mutex until every required helper exists and
     * every item is queued, so the first pread cannot start during startup. */
    uint32_t needed=count<p->workers?count:p->workers;
    uint32_t helpers=needed?needed-1:0;
    while(p->started<helpers) {
        if(pthread_create(&p->threads[p->started],&p->attr,work,p)) {
            p->failed=1;pthread_mutex_unlock(&p->mutex);
            return fail(e,LIE_BACKEND_FAILED,"Shared gather worker creation failed before batch publication");
        }
        ++p->started;
    }
    batch *b=&p->batches[index];*b=(batch){.run=run,.context=arg,.count=count,.active=1,.results=b->results};++p->active;
    /* The configured count is participating threads, including this caller.
     * Publish the complete run list before waking helpers. Caller and
     * persistent helpers then race for every item; no participant is pinned
     * to a single row while other run sizes differ. */
    for(uint32_t i=0;i<count;++i) {
        if(p->queued>=p->queue_capacity)abort();
        p->jobs[(p->head+p->queued)%p->queue_capacity]=(job){index,i};++p->queued;
    }
    pthread_cond_broadcast(&p->work);
    pthread_mutex_unlock(&p->mutex);
    /* Match the native reader's caller-side work loop. The dispatcher keeps
     * claiming queued runs until they are all claimed; helper threads use the
     * same queue and the shared running limit includes this caller. */
    lie_io_pool *previous=executing;executing=p;
    for(;;) {
        pthread_mutex_lock(&p->mutex);
        while(p->queued && p->running>=p->workers)pthread_cond_wait(&p->changed,&p->mutex);
        job j;lie_io_item item_run;void *item_arg;
        if(!claim_locked(p,&j,&item_run,&item_arg)) { pthread_mutex_unlock(&p->mutex);break; }
        pthread_mutex_unlock(&p->mutex);execute(p,j,item_run,item_arg);
    }
    executing=previous;
    pthread_mutex_lock(&p->mutex);while(b->done<count)pthread_cond_wait(&p->changed,&p->mutex);
    lie_status result=b->aborted?b->first_error.status:LIE_OK;
    if(b->aborted && e)*e=b->first_error.error;
    b->active=0;b->context=NULL;b->run=NULL;--p->active;pthread_mutex_unlock(&p->mutex);return result;
}
lie_status lie_io_pool_plan_sized(const lie_io_pool_options *o,uint32_t max_items,size_t *out,lie_error *e) {
    if(!o || !out || !o->workers || o->workers>WORKERS || !max_items || max_items>1048576)return fail(e,LIE_INVALID,"Invalid shared I/O gather pool plan");
    size_t per=BATCHES*(sizeof(item_result)+sizeof(job));
    if(max_items>(SIZE_MAX-sizeof(lie_io_pool))/per)return fail(e,LIE_RESOURCE_LIMIT,"Shared gather pool storage overflows");
    *out=sizeof(lie_io_pool)+(size_t)max_items*per;return LIE_OK;
}
lie_status lie_io_pool_plan(const lie_io_pool_options *o,size_t *out,lie_error *e) { return lie_io_pool_plan_sized(o,ITEMS,out,e); }
lie_status lie_io_pool_create_sized(const lie_io_pool_options *o,uint32_t max_items,lie_wake *notice,lie_io_pool **out,lie_error *e) {
    if(!out || *out || !notice)return fail(e,LIE_INVALID,"Invalid shared gather pool destination");
    size_t bytes;lie_status r=lie_io_pool_plan_sized(o,max_items,&bytes,e);if(r!=LIE_OK)return r;
    if(bytes>o->memory_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Shared gather pool exceeds heap budget");
    lie_io_pool *p=calloc(1,bytes);if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate shared gather pool");
    p->owner=pthread_self();p->notice=notice;p->workers=o->workers;p->provider=(lie_io_batch){p,dispatch};
    p->storage_bytes=bytes;p->max_items=max_items;p->queue_capacity=BATCHES*max_items;
    for(uint32_t i=0;i<BATCHES;++i)p->batches[i].results=(void*)(p->storage+(size_t)i*max_items*sizeof(item_result));
    p->jobs=(void*)(p->storage+(size_t)BATCHES*max_items*sizeof(item_result));
    if(pthread_mutex_init(&p->mutex,NULL))goto heap;
    if(pthread_cond_init(&p->work,NULL))goto mutex;
    if(pthread_cond_init(&p->changed,NULL))goto work_cond;
    if(pthread_attr_init(&p->attr))goto changed;
    if(pthread_attr_setstacksize(&p->attr,LIE_IO_WORKER_STACK_BYTES))goto attr;
    *out=p;return LIE_OK;
attr:pthread_attr_destroy(&p->attr);
changed:pthread_cond_destroy(&p->changed);
work_cond:pthread_cond_destroy(&p->work);
mutex:pthread_mutex_destroy(&p->mutex);
heap:free(p);return fail(e,LIE_BACKEND_FAILED,"Cannot initialize shared gather synchronization");
}
lie_status lie_io_pool_create(const lie_io_pool_options *o,lie_wake *notice,lie_io_pool **out,lie_error *e) { return lie_io_pool_create_sized(o,ITEMS,notice,out,e); }
const lie_io_batch *lie_io_pool_batch(const lie_io_pool *p) { return p?&p->provider:NULL; }
lie_status lie_io_pool_snapshot(lie_io_pool *p,lie_io_pool_state *out,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;if(!out)return fail(e,LIE_INVALID,"Missing shared gather snapshot");
    pthread_mutex_lock(&p->mutex);*out=(lie_io_pool_state){p->workers,p->started,p->done,p->active,p->queued,p->running,p->stopping,p->failed,p->storage_bytes,(uint64_t)(p->workers-1)*LIE_IO_WORKER_STACK_BYTES};pthread_mutex_unlock(&p->mutex);return LIE_OK;
}
lie_status lie_io_pool_stop(lie_io_pool *p,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    pthread_mutex_lock(&p->mutex);p->stopping=1;pthread_cond_broadcast(&p->work);pthread_mutex_unlock(&p->mutex);return LIE_OK;
}
lie_status lie_io_pool_close(lie_io_pool **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing shared gather pool handle");
    lie_io_pool *p=*out;if(!p)return LIE_OK;lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    pthread_mutex_lock(&p->mutex);
    if(p->active) { pthread_mutex_unlock(&p->mutex);return fail(e,LIE_INVALID,"Shared gather pool still has caller batches"); }
    p->stopping=1;pthread_cond_broadcast(&p->work);uint32_t done=p->done,started=p->started;pthread_mutex_unlock(&p->mutex);
    if(done!=started)return fail(e,LIE_INVALID,"Shared gather workers are still retiring");
    while(p->joined<p->started) { if(pthread_join(p->threads[p->joined],NULL))return fail(e,LIE_BACKEND_FAILED,"Cannot join retired shared gather worker");++p->joined; }
    pthread_attr_destroy(&p->attr);pthread_cond_destroy(&p->changed);pthread_cond_destroy(&p->work);pthread_mutex_destroy(&p->mutex);free(p);*out=NULL;return LIE_OK;
}
