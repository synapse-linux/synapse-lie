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
    item_result *results;
} batch;
typedef struct { uint32_t batch,item; } job;
struct lie_io_pool {
    pthread_t owner,threads[WORKERS];pthread_attr_t attr;
    pthread_mutex_t mutex;pthread_cond_t work,changed;
    lie_wake *notice;lie_io_batch provider;batch batches[BATCHES];job *jobs;
    size_t storage_bytes;uint32_t max_items,queue_capacity;
    uint32_t workers,started,done,joined,head,queued,running,active,stopping,failed;
    uint64_t idle_credits;
    unsigned char storage[];
};
static _Thread_local lie_io_pool *executing;
static lie_status fail(lie_error *e,lie_status r,const char *s) { if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r; }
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
        job j=p->jobs[p->head];p->head=(p->head+1)%p->queue_capacity;--p->queued;++p->running;
        batch *b=&p->batches[j.batch];lie_io_item run=b->run;void *arg=b->context;
        pthread_mutex_unlock(&p->mutex);lie_error e={0};lie_status r=run(arg,j.item,&e);e.message[sizeof(e.message)-1]=0;
        if((unsigned)r>(unsigned)LIE_RESOURCE_LIMIT) { r=LIE_BACKEND_FAILED;fail(&e,r,"Invalid shared gather item status"); }
        pthread_mutex_lock(&p->mutex);b->results[j.item]=(item_result){r,e};++b->done;--p->running;
        if(p->idle_credits!=UINT64_MAX)++p->idle_credits;
        pthread_cond_broadcast(&p->changed);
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
    batch *b=&p->batches[index];*b=(batch){.run=run,.context=arg,.count=count,.active=1,.results=b->results};++p->active;
    pthread_mutex_unlock(&p->mutex);
    for(uint32_t i=0;i<count;++i) {
        pthread_mutex_lock(&p->mutex);lie_status refusal=LIE_OK;
        if(p->stopping || p->failed)refusal=LIE_BACKEND_FAILED;
        else if(p->idle_credits)--p->idle_credits;
        else if(p->started<p->workers) {
            if(pthread_create(&p->threads[p->started],&p->attr,work,p)) { p->failed=1;refusal=LIE_BACKEND_FAILED; }
            else ++p->started;
        }
        if(refusal!=LIE_OK) {
            for(uint32_t k=i;k<count;++k) { b->results[k].status=refusal;fail(&b->results[k].error,refusal,"Shared gather worker creation or submission failed");++b->done; }
            pthread_cond_broadcast(&p->changed);pthread_mutex_unlock(&p->mutex);break;
        }
        if(p->queued>=p->queue_capacity)abort(); /* Both admitted batches fit the planned ring. */
        p->jobs[(p->head+p->queued)%p->queue_capacity]=(job){index,i};++p->queued;
        pthread_cond_signal(&p->work);pthread_mutex_unlock(&p->mutex);
    }
    pthread_mutex_lock(&p->mutex);while(b->done<count)pthread_cond_wait(&p->changed,&p->mutex);
    lie_status result=LIE_OK;
    for(uint32_t i=0;i<count;++i)if(b->results[i].status!=LIE_OK) { result=b->results[i].status;if(e)*e=b->results[i].error;break; }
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
    pthread_mutex_lock(&p->mutex);*out=(lie_io_pool_state){p->workers,p->started,p->done,p->active,p->queued,p->running,p->stopping,p->failed,p->storage_bytes,(uint64_t)p->workers*LIE_IO_WORKER_STACK_BYTES};pthread_mutex_unlock(&p->mutex);return LIE_OK;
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
