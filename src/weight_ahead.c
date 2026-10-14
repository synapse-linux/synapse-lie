/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* TensorFold ReadAhead from direct_read.py, source pin
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788. Frozen LICENSE/NOTICE retained.
 * LIE bounded admission, creator/loan ownership and wake contracts are MIT. */
#include "lie/weight_ahead.h"
#include "lie/io.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define NONE UINT32_MAX
enum { ITEM_FREE,ITEM_QUEUED,ITEM_LOAN,ITEM_DROPPED };
enum { RUN_FREE,RUN_QUEUED,RUN_RUNNING,RUN_READY };
struct lie_weight_tensor {
    lie_weight_ahead *ahead;
    lie_weight_run_item item;
    const void *data;size_t bytes;
    uint32_t run,ordinal,next,state,cut_retired;
};
typedef struct {
    lie_weight_source source;
    lie_direct_host *host;void *packet;
    uint64_t host_budget,admitted;
    uint32_t first,count,keys,loans,state,next,source_retired,live_next;
    lie_status status;lie_error error;
} future;
struct lie_weight_ahead {
    pthread_t owner,threads[LIE_WEIGHT_AHEAD_WORKERS];pthread_attr_t attr;
    pthread_mutex_t mutex;pthread_cond_t work,changed;
    lie_direct_reader *reader;lie_wake *notice;lie_weight_ahead_backend backend;
    lie_weight_ahead_options options;lie_weight_ahead_sizes sizes;
    lie_weight_tensor *items;future *runs;
    lie_weight_run_item *filtered,*ordered;lie_weight_run *planned;
    uint64_t *host_plans,*device_plans;
    uint32_t *map,*unique,*jobs;void *workspace;size_t workspace_bytes;
    uint32_t map_slots,free_item,free_run,free_items,free_runs,live_head;
    uint32_t head,queued,running,started,done,joined,stopping,failed,loans,entered;
    uint64_t submitted_runs,submitted_keys,taken_keys,dropped_keys,admitted;
    unsigned char storage[];
};
static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return s;
}
static lie_status owner(lie_weight_ahead *p,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing original weight read-ahead owner");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Weight read-ahead belongs to another creator");
    if(p->entered)return fail(e,LIE_INVALID,"Recursive weight read-ahead operation");
    return LIE_OK;
}
static uint32_t slots(uint32_t n) {uint32_t v=2;while(v<2*n)v*=2;return v;}
static uint32_t hash(uint64_t key,uint32_t mask) {
    key^=key>>30;key*=UINT64_C(0xbf58476d1ce4e5b9);key^=key>>27;
    key*=UINT64_C(0x94d049bb133111eb);return (uint32_t)(key^(key>>31))&mask;
}
static uint32_t lookup(lie_weight_ahead *p,uint64_t key,uint32_t *position) {
    uint32_t mask=p->map_slots-1,at=hash(key,mask),empty=NONE;
    for(uint32_t n=0;n<p->map_slots;++n,at=(at+1)&mask) {
        uint32_t entry=p->map[at];
        if(!entry) {if(position)*position=empty==NONE?at:empty;return NONE;}
        if(entry==NONE) {if(empty==NONE)empty=at;continue;}
        if(p->items[entry-1].item.key==key) {if(position)*position=at;return entry-1;}
    }
    if(position)*position=empty;
    return NONE;
}
lie_status lie_weight_ahead_plan(const lie_weight_ahead_options *o,lie_weight_ahead_sizes *out,lie_error *e) {
    if(!o || !out || !o->max_items || o->max_items>1048576)
        return fail(e,LIE_INVALID,"Invalid original weight read-ahead envelope");
    size_t workspace;lie_status s=lie_weight_runs_workspace(o->max_items,&workspace,e);if(s!=LIE_OK)return s;
    uint64_t bytes=sizeof(lie_weight_ahead)+(uint64_t)o->max_items*
        (sizeof(lie_weight_tensor)+sizeof(future)+2*sizeof(lie_weight_run_item)+sizeof(lie_weight_run)+sizeof(uint32_t)+2*sizeof(uint64_t));
    bytes+=(uint64_t)slots(o->max_items)*2*sizeof(uint32_t)+workspace;
    if(bytes>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Weight read-ahead metadata exceeds address space");
    uint64_t stacks=(uint64_t)LIE_WEIGHT_AHEAD_WORKERS*LIE_IO_WORKER_STACK_BYTES;
    if(stacks>UINT64_MAX-bytes)return fail(e,LIE_RESOURCE_LIMIT,"Weight read-ahead stack envelope overflows");
    *out=(lie_weight_ahead_sizes){bytes,stacks,bytes+stacks};return LIE_OK;
}
static lie_status checked(lie_status s,lie_error *e) {
    if((unsigned)s>LIE_RESOURCE_LIMIT)return fail(e,LIE_BACKEND_FAILED,"Invalid weight read-ahead backend status");
    if(e)e->message[sizeof(e->message)-1]=0;
    return s;
}
static void *worker(void *context) {
    lie_weight_ahead *p=context;pthread_mutex_lock(&p->mutex);
    for(;;) {
        while(!p->queued && !p->stopping)pthread_cond_wait(&p->work,&p->mutex);
        if(!p->queued && p->stopping) {
            ++p->done;pthread_cond_broadcast(&p->changed);lie_wake_signal(p->notice);
            pthread_mutex_unlock(&p->mutex);return NULL;
        }
        uint32_t index=p->jobs[p->head];p->head=(p->head+1)%p->options.max_items;
        --p->queued;++p->running;future *f=p->runs+index;f->state=RUN_RUNNING;
        pthread_mutex_unlock(&p->mutex);lie_error error={0};
        lie_status s=lie_direct_reader_host(p->reader,&f->source,1,f->host_budget,&f->host,&error);
        if(s==LIE_OK)s=checked(p->backend.open(p->backend.context,lie_direct_host_data(f->host),
            lie_direct_host_bytes(f->host),f->count,&f->packet,&error),&error);
        if(s==LIE_OK && !f->packet)s=fail(&error,LIE_BACKEND_FAILED,"Weight read-ahead upload returned no packet");
        for(uint32_t at=f->first;s==LIE_OK && at!=NONE;at=p->items[at].next) {
            lie_weight_tensor *t=p->items+at;
            s=checked(p->backend.cut(p->backend.context,f->packet,t->ordinal,
                (size_t)(t->item.source.offset-f->source.offset),(size_t)t->item.source.bytes,&error),&error);
        }
        if(s==LIE_OK)s=checked(p->backend.record(p->backend.context,f->packet,&error),&error);
        pthread_mutex_lock(&p->mutex);f->status=s;f->error=error;f->state=RUN_READY;--p->running;
        if(s!=LIE_OK)p->failed=1;
        pthread_cond_broadcast(&p->changed);lie_wake_signal(p->notice);
    }
}
lie_status lie_weight_ahead_create(const lie_weight_ahead_options *o,lie_direct_reader *reader,lie_wake *notice,
    const lie_weight_ahead_backend *b,lie_weight_ahead **out,lie_error *e) {
    if(!out || *out || !reader || !notice || !b || b->abi_version!=1 || b->struct_bytes!=sizeof(*b) ||
       !b->plan || !b->open || !b->cut || !b->record || !b->view || !b->source_done || !b->discard || !b->retire || b->ordered_consumers>1)
        return fail(e,LIE_INVALID,"Invalid weight read-ahead backend or destination");
    lie_weight_ahead_sizes sizes;lie_status s=lie_weight_ahead_plan(o,&sizes,e);if(s!=LIE_OK)return s;
    if(sizes.total_bytes>o->memory_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Weight read-ahead exceeds metadata and stack budget");
    lie_weight_ahead *p=calloc(1,(size_t)sizes.metadata_bytes);
    if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate weight read-ahead metadata");
    p->owner=pthread_self();p->reader=reader;p->notice=notice;p->backend=*b;p->options=*o;p->sizes=sizes;
    p->free_items=p->free_runs=o->max_items;p->map_slots=slots(o->max_items);
    p->live_head=NONE;
    unsigned char *at=p->storage;
#define STORAGE(field,type,count) p->field=(void*)at;at+=(size_t)(count)*sizeof(type)
    STORAGE(items,lie_weight_tensor,o->max_items);STORAGE(runs,future,o->max_items);
    STORAGE(filtered,lie_weight_run_item,o->max_items);STORAGE(ordered,lie_weight_run_item,o->max_items);
    STORAGE(planned,lie_weight_run,o->max_items);
    /* Keep the qsort workspace naturally aligned before the U32-only rings. */
    lie_weight_runs_workspace(o->max_items,&p->workspace_bytes,NULL);p->workspace=at;at+=p->workspace_bytes;
    STORAGE(host_plans,uint64_t,o->max_items);STORAGE(device_plans,uint64_t,o->max_items);
    STORAGE(map,uint32_t,p->map_slots);STORAGE(unique,uint32_t,p->map_slots);STORAGE(jobs,uint32_t,o->max_items);
#undef STORAGE
    for(uint32_t i=0;i<o->max_items;++i) {
        p->items[i].ahead=p;p->items[i].next=i+1<o->max_items?i+1:NONE;
        p->runs[i].next=i+1<o->max_items?i+1:NONE;
    }
    if(pthread_mutex_init(&p->mutex,NULL))goto heap;
    if(pthread_cond_init(&p->work,NULL))goto mutex;
    if(pthread_cond_init(&p->changed,NULL))goto work_cond;
    if(pthread_attr_init(&p->attr))goto changed;
    if(pthread_attr_setstacksize(&p->attr,LIE_IO_WORKER_STACK_BYTES))goto attr;
    s=lie_direct_reader_pin(reader,e);if(s!=LIE_OK)goto attr;
    *out=p;return LIE_OK;
attr:pthread_attr_destroy(&p->attr);
changed:pthread_cond_destroy(&p->changed);
work_cond:pthread_cond_destroy(&p->work);
mutex:pthread_mutex_destroy(&p->mutex);
heap:free(p);return s!=LIE_OK?s:fail(e,LIE_BACKEND_FAILED,"Cannot initialize weight read-ahead synchronization");
}
static lie_status queue_impl(lie_weight_ahead *p,const lie_weight_run_item *items,uint32_t count,lie_error *e) {
    if((count && !items) || count>p->options.max_items)return fail(e,LIE_INVALID,"Invalid weight read-ahead input");
    pthread_mutex_lock(&p->mutex);uint32_t stopped=p->stopping || p->failed;pthread_mutex_unlock(&p->mutex);
    if(stopped)return fail(e,LIE_BACKEND_FAILED,"Weight read-ahead is stopped or failed");
    uint32_t n=0,mask=p->map_slots-1;memset(p->unique,0,(size_t)p->map_slots*sizeof(uint32_t));
    for(uint32_t i=0;i<count;++i) {
        if(lookup(p,items[i].key,NULL)!=NONE)continue;
        uint32_t at=hash(items[i].key,mask);
        while(p->unique[at]) {
            if(p->filtered[p->unique[at]-1].key==items[i].key)
                return fail(e,LIE_INVALID,"Duplicate key in weight read-ahead submission");
            at=(at+1)&mask;
        }
        p->filtered[n]=items[i];p->unique[at]=++n;
    }
    if(n>p->free_items)return fail(e,LIE_RESOURCE_LIMIT,"Weight read-ahead tensor slots are still borrowed");
    uint32_t nr=0;lie_status s=lie_weight_runs_build(p->filtered,n,p->options.max_items,p->workspace,
        p->workspace_bytes,p->ordered,p->planned,&nr,e);if(s!=LIE_OK)return s;
    if(nr>p->free_runs)return fail(e,LIE_RESOURCE_LIMIT,"Weight read-ahead future slots are still borrowed");
    uint64_t admitted=0;
    /* Store the complete scalar plans before any job becomes visible. */
    for(uint32_t i=0;i<nr;++i) {
        lie_weight_run *r=p->planned+i;uint64_t host,gpu,cut_bytes=0;
        for(uint32_t k=0;k<r->count;++k) {
            uint64_t bytes=p->ordered[r->first+k].source.bytes;
            if(bytes>UINT64_MAX-cut_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Weight read-ahead cut envelope overflows");
            cut_bytes+=bytes;
        }
        s=lie_direct_reader_host_plan(&r->source,1,&host,e);if(s!=LIE_OK)return s;
        s=checked(p->backend.plan(p->backend.context,(size_t)r->source.bytes,r->count,cut_bytes,&gpu,e),e);if(s!=LIE_OK)return s;
        if(gpu>UINT64_MAX-host || host+gpu>UINT64_MAX-admitted)
            return fail(e,LIE_RESOURCE_LIMIT,"Weight read-ahead resident envelope overflows");
        p->host_plans[i]=host;p->device_plans[i]=gpu;
        admitted+=host+gpu;
    }
    uint64_t available=p->options.memory_budget_bytes-p->sizes.total_bytes;
    if(p->admitted>available || admitted>available-p->admitted)
        return fail(e,LIE_RESOURCE_LIMIT,"Weight read-ahead exceeds its complete resident budget");
    pthread_mutex_lock(&p->mutex);
    if(p->stopping || p->failed) {
        pthread_mutex_unlock(&p->mutex);return fail(e,LIE_BACKEND_FAILED,"Weight read-ahead failed during admission");
    }
    uint32_t wanted=p->queued+p->running+nr;if(wanted>LIE_WEIGHT_AHEAD_WORKERS)wanted=LIE_WEIGHT_AHEAD_WORKERS;
    while(p->started<wanted) {
        if(pthread_create(p->threads+p->started,&p->attr,worker,p)) {
            p->failed=1;pthread_mutex_unlock(&p->mutex);
            return fail(e,LIE_BACKEND_FAILED,"Cannot start original weight read-ahead worker");
        }
        ++p->started;
    }
    /* Everything is admitted before publishing any new job. */
    for(uint32_t i=0;i<nr;++i) {
        lie_weight_run *r=p->planned+i;uint32_t ri=p->free_run;p->free_run=p->runs[ri].next;--p->free_runs;
        future *f=p->runs+ri;*f=(future){.source=r->source,.first=NONE,.count=r->count,.keys=r->count,
            .state=RUN_QUEUED,.live_next=p->live_head};p->live_head=ri;
        f->host_budget=p->host_plans[i];f->admitted=f->host_budget+p->device_plans[i];p->admitted+=f->admitted;
        uint32_t previous=NONE;
        for(uint32_t k=0;k<r->count;++k) {
            uint32_t ti=p->free_item;p->free_item=p->items[ti].next;--p->free_items;
            lie_weight_tensor *t=p->items+ti;*t=(lie_weight_tensor){.ahead=p,.item=p->ordered[r->first+k],
                .run=ri,.ordinal=k,.next=NONE,.state=ITEM_QUEUED};
            if(previous==NONE)f->first=ti;else p->items[previous].next=ti;previous=ti;
            uint32_t position;lookup(p,t->item.key,&position);if(position==NONE)abort();p->map[position]=ti+1;
        }
        p->jobs[(p->head+p->queued)%p->options.max_items]=ri;++p->queued;
    }
    p->submitted_runs+=nr;p->submitted_keys+=n;pthread_cond_broadcast(&p->work);pthread_mutex_unlock(&p->mutex);return LIE_OK;
}
lie_status lie_weight_ahead_queue(lie_weight_ahead *p,const lie_weight_run_item *items,uint32_t count,lie_error *e) {
    lie_status s=owner(p,e);if(s!=LIE_OK)return s;p->entered=1;s=queue_impl(p,items,count,e);p->entered=0;return s;
}
lie_status lie_weight_ahead_poll(lie_weight_ahead *p,uint64_t key,uint32_t *present,uint32_t *ready,lie_error *e) {
    lie_status s=owner(p,e);if(s!=LIE_OK)return s;if(!present || !ready || present==ready)return fail(e,LIE_INVALID,"Missing weight future state outputs");
    uint32_t at=lookup(p,key,NULL);*present=at!=NONE;*ready=0;
    if(at!=NONE) {pthread_mutex_lock(&p->mutex);*ready=p->runs[p->items[at].run].state==RUN_READY;pthread_mutex_unlock(&p->mutex);}return LIE_OK;
}
lie_status lie_weight_ahead_take(lie_weight_ahead *p,uint64_t key,lie_weight_tensor **out,uint32_t *present,lie_error *e) {
    lie_status s=owner(p,e);if(s!=LIE_OK)return s;
    if(!out || *out || !present)return fail(e,LIE_INVALID,"Invalid weight tensor loan destination");
    uint32_t position,at=lookup(p,key,&position);*present=at!=NONE;if(at==NONE)return LIE_OK;
    p->entered=1;lie_weight_tensor *t=p->items+at;future *f=p->runs+t->run;
    p->map[position]=NONE;t->state=ITEM_DROPPED;--f->keys;++p->taken_keys;
    pthread_mutex_lock(&p->mutex);while(f->state!=RUN_READY)pthread_cond_wait(&p->changed,&p->mutex);
    s=f->status;if(s!=LIE_OK && e)*e=f->error;pthread_mutex_unlock(&p->mutex);
    if(s==LIE_OK)s=checked(p->backend.view(p->backend.context,f->packet,t->ordinal,&t->data,&t->bytes,e),e);
    if(s==LIE_OK && (t->bytes!=t->item.source.bytes || (t->bytes && !t->data)))
        s=fail(e,LIE_BACKEND_FAILED,"Weight upload view differs from its immutable tensor extent");
    if(s==LIE_OK) {t->state=ITEM_LOAN;++f->loans;++p->loans;*out=t;}
    p->entered=0;return s;
}
const void *lie_weight_tensor_data(const lie_weight_tensor *t) {return t && t->state==ITEM_LOAN?t->data:NULL;}
size_t lie_weight_tensor_bytes(const lie_weight_tensor *t) {return t && t->state==ITEM_LOAN?t->bytes:0;}
lie_status lie_weight_tensor_release(lie_weight_tensor **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing weight tensor loan handle");
    lie_weight_tensor *t=*out;if(!t)return LIE_OK;
    lie_status s=owner(t->ahead,e);if(s!=LIE_OK)return s;
    if(t->state!=ITEM_LOAN)return fail(e,LIE_INVALID,"Weight tensor is not a consumer loan");
    --t->ahead->runs[t->run].loans;--t->ahead->loans;t->state=ITEM_DROPPED;t->data=NULL;t->bytes=0;*out=NULL;return LIE_OK;
}
lie_status lie_weight_tensor_retire_ordered(lie_weight_tensor **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing ordered weight tensor loan handle");
    lie_weight_tensor *t=*out;if(!t)return LIE_OK;lie_weight_ahead *p=t->ahead;
    lie_status s=owner(p,e);if(s!=LIE_OK)return s;
    if(t->state!=ITEM_LOAN)return fail(e,LIE_INVALID,"Weight tensor is not a consumer loan");
    if(!p->backend.ordered_consumers)return fail(e,LIE_UNSUPPORTED,"Weight backend has no recorded consumer retirement");
    p->entered=1;future *f=p->runs+t->run;
    s=checked(p->backend.discard(p->backend.context,f->packet,t->ordinal,e),e);p->entered=0;
    if(s!=LIE_OK)return s;
    t->cut_retired=1;
    return lie_weight_tensor_release(out,e);
}
lie_status lie_weight_ahead_drop(lie_weight_ahead *p,const uint64_t *keys,uint32_t count,lie_error *e) {
    lie_status s=owner(p,e);if(s!=LIE_OK)return s;if((count && !keys) || count>p->options.max_items)return fail(e,LIE_INVALID,"Invalid weight keys to drop");
    for(uint32_t i=0;i<count;++i) {
        uint32_t position,at=lookup(p,keys[i],&position);if(at==NONE)continue;
        lie_weight_tensor *t=p->items+at;p->map[position]=NONE;t->state=ITEM_DROPPED;
        --p->runs[t->run].keys;++p->dropped_keys;
    }
    return LIE_OK;
}
lie_status lie_weight_tensor_detach(lie_weight_tensor **out,lie_weight_detached_tensor *destination,lie_error *e) {
    if(!out || !*out || !destination || destination->data || destination->bytes)
        return fail(e,LIE_INVALID,"Invalid detached weight tensor destination or loan");
    lie_weight_tensor *t=*out;lie_weight_ahead *p=t->ahead;lie_status s=owner(p,e);if(s!=LIE_OK)return s;
    if(t->state!=ITEM_LOAN || !t->data || !t->bytes || t->cut_retired)
        return fail(e,LIE_INVALID,"Weight tensor is not a transferable consumer loan");
    if(!p->backend.ordered_consumers || !p->backend.detach)
        return fail(e,LIE_UNSUPPORTED,"Weight backend has no persistent allocation transfer");
    future *f=p->runs+t->run;p->entered=1;
    s=checked(p->backend.detach(p->backend.context,f->packet,t->ordinal,e),e);p->entered=0;
    if(s!=LIE_OK)return s;
    *destination=(lie_weight_detached_tensor){(void*)t->data,t->bytes};
    --f->loans;--p->loans;t->cut_retired=1;t->state=ITEM_DROPPED;t->data=NULL;t->bytes=0;*out=NULL;return LIE_OK;
}
static lie_status collect(lie_weight_ahead *p,uint32_t wait,lie_error *e) {
    uint32_t *link=&p->live_head;
    while(*link!=NONE) {
        uint32_t i=*link;
        future *f=p->runs+i;pthread_mutex_lock(&p->mutex);uint32_t ready=f->state==RUN_READY;pthread_mutex_unlock(&p->mutex);
        if(!ready) {link=&f->live_next;continue;}
        if(f->packet)for(uint32_t at=f->first;at!=NONE;at=p->items[at].next) {
            lie_weight_tensor *t=p->items+at;
            if(t->state==ITEM_DROPPED && !t->cut_retired) {
                lie_status s=checked(p->backend.discard(p->backend.context,f->packet,t->ordinal,e),e);
                if(s!=LIE_OK)return s;
                t->cut_retired=1;
            }
        }
        if(!f->source_retired) {
            uint32_t complete=!f->packet;
            if(f->packet) {lie_status s=checked(p->backend.source_done(p->backend.context,f->packet,wait,&complete,e),e);if(s!=LIE_OK)return s;}
            if(complete>1)return fail(e,LIE_BACKEND_FAILED,"Invalid weight upload completion result");
            if(!complete) {link=&f->live_next;continue;}
            lie_status s=lie_direct_host_close(&f->host,e);if(s!=LIE_OK)return s;f->source_retired=1;
        }
        if(f->keys || f->loans) {link=&f->live_next;continue;}
        if(f->packet) {lie_status s=checked(p->backend.retire(p->backend.context,&f->packet,e),e);if(s!=LIE_OK)return s;
            if(f->packet)return fail(e,LIE_BACKEND_FAILED,"Weight upload retirement retained a successful packet");}
        for(uint32_t at=f->first;at!=NONE;) {
            lie_weight_tensor *t=p->items+at;uint32_t next=t->next;
            t->state=ITEM_FREE;t->next=p->free_item;p->free_item=at;++p->free_items;at=next;
        }
        *link=f->live_next;p->admitted-=f->admitted;f->state=RUN_FREE;f->next=p->free_run;p->free_run=i;++p->free_runs;
    }
    return LIE_OK;
}
lie_status lie_weight_ahead_collect(lie_weight_ahead *p,lie_error *e) {
    lie_status s=owner(p,e);if(s!=LIE_OK)return s;p->entered=1;s=collect(p,0,e);p->entered=0;return s;
}
lie_status lie_weight_ahead_snapshot(lie_weight_ahead *p,lie_weight_ahead_state *out,lie_error *e) {
    lie_status s=owner(p,e);if(s!=LIE_OK)return s;if(!out)return fail(e,LIE_INVALID,"Missing weight read-ahead snapshot");
    pthread_mutex_lock(&p->mutex);uint32_t ready=0,keys=0;
    for(uint32_t i=p->live_head;i!=NONE;i=p->runs[i].live_next) {ready+=p->runs[i].state==RUN_READY;keys+=p->runs[i].keys;}
    *out=(lie_weight_ahead_state){p->started,p->done,p->queued,p->running,ready,keys,p->loans,p->stopping,p->failed,
        p->submitted_runs,p->submitted_keys,p->taken_keys,p->dropped_keys,p->admitted+p->sizes.total_bytes};
    pthread_mutex_unlock(&p->mutex);return LIE_OK;
}
lie_status lie_weight_ahead_close(lie_weight_ahead **out,uint32_t wait,lie_error *e) {
    if(!out || wait>1)return fail(e,LIE_INVALID,"Invalid weight read-ahead close request");
    lie_weight_ahead *p=*out;if(!p)return LIE_OK;lie_status s=owner(p,e);if(s!=LIE_OK)return s;
    if(p->loans)return fail(e,LIE_INVALID,"Weight read-ahead still has GPU consumer loans");
    p->entered=1;pthread_mutex_lock(&p->mutex);p->stopping=1;
    while(p->queued) {
        uint32_t ri=p->jobs[p->head];p->head=(p->head+1)%p->options.max_items;--p->queued;
        future *f=p->runs+ri;f->state=RUN_READY;f->status=LIE_CANCELLED;
        fail(&f->error,LIE_CANCELLED,"Weight read-ahead cancelled before worker dispatch");
    }
    pthread_cond_broadcast(&p->work);
    for(uint32_t i=p->live_head;i!=NONE;i=p->runs[i].live_next)
        for(uint32_t at=p->runs[i].first;at!=NONE;at=p->items[at].next)if(p->items[at].state==ITEM_QUEUED) {
            p->items[at].state=ITEM_DROPPED;--p->runs[i].keys;++p->dropped_keys;
        }
    memset(p->map,0,(size_t)p->map_slots*sizeof(uint32_t));
    while(wait && p->done!=p->started)pthread_cond_wait(&p->changed,&p->mutex);
    uint32_t done=p->done==p->started;pthread_mutex_unlock(&p->mutex);
    if(!done) {s=fail(e,LIE_INVALID,"Started weight read-ahead workers are still retiring");goto retained;}
    while(p->joined<p->started) {
        if(pthread_join(p->threads[p->joined],NULL)) {s=fail(e,LIE_BACKEND_FAILED,"Cannot join retired weight read-ahead worker");goto retained;}
        ++p->joined;
    }
    s=collect(p,1,e);if(s!=LIE_OK)goto retained;
    if(p->free_runs!=p->options.max_items) {s=fail(e,LIE_INVALID,"Weight read-ahead uploads are still retiring");goto retained;}
    s=lie_direct_reader_unpin(p->reader,e);if(s!=LIE_OK)goto retained;
    pthread_attr_destroy(&p->attr);pthread_cond_destroy(&p->changed);pthread_cond_destroy(&p->work);pthread_mutex_destroy(&p->mutex);
    free(p);*out=NULL;return LIE_OK;
retained:p->entered=0;return s;
}
uint32_t lie_weight_ahead_ordered_consumers(const lie_weight_ahead *p) {
    return p && pthread_equal(p->owner,pthread_self())?p->backend.ordered_consumers:0;
}
