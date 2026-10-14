/* SPDX-License-Identifier: MIT */
/* Independent C17 native allocator policy at PyTorch9186a08b2c. Original source
 * and retained license: third_party/pytorch-9186a08b2c-caching. No Torch types.
 * Single-queue behavior is preserved; queued mode adds native stream keys,
 * record_stream delayed free and per-stream event FIFOs behind a pool mutex. */
#include "lie/cache_pool.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#define MIB UINT64_C(1048576)
#define NONE UINT32_MAX
#define PRIVATE_LIMIT 16u
typedef struct {
    uint64_t offset,bytes,requested,uses,capture_uses;
    uint32_t segment,previous,next,pending,retiring,first_event,deferred;
} block;
typedef struct {void *data;uint64_t bytes,registration;uint32_t small,queue,private_slot;} segment;
typedef struct {uint64_t generation;uint32_t handle,references;} private_pool;
typedef struct {uintptr_t key;uint32_t head,tail;} queue;
typedef struct {void *event;uint32_t block,queue,next,recorded,ready,block_next;} pending_event;
struct lie_cache_pool {
    pthread_t owner;pthread_mutex_t mutex;
    lie_cache_pool_options options;lie_cache_pool_ops ops;void *context;
    lie_cache_pool_status status;block *blocks;segment *segments;
    lie_cache_pool_events events;queue *queues;pending_event *pending;
    uint32_t max_queues,max_events,queue_count,event_free,free_events,worker_borrows;
    uint64_t registration;
    private_pool private_pools[PRIVATE_LIMIT];
    uint64_t private_generation;
    uint32_t private_active,private_queue;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return s;
}
/* On success the caller holds the recursive lock. Borrowed workers use only
 * explicit queue APIs; legacy calls retain their original creator contract. */
static lie_status enter(lie_cache_pool *p,uint32_t workers,uint32_t failed,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing cache pool");
    pthread_mutex_lock(&p->mutex);
    if(!pthread_equal(p->owner,pthread_self()) && !(workers && p->queues && p->worker_borrows)) {
        pthread_mutex_unlock(&p->mutex);return fail(e,LIE_WRONG_OWNER,"Cache pool belongs to another thread");
    }
    if(p->status.failed && !failed) {
        pthread_mutex_unlock(&p->mutex);return fail(e,LIE_BACKEND_FAILED,"Cache pool is poisoned");
    }
    return LIE_OK;
}
static lie_status leave(lie_cache_pool *p,lie_status s) {pthread_mutex_unlock(&p->mutex);return s;}
static lie_status retire_locked(lie_cache_pool *,uint32_t,lie_cache_buffer,lie_error *);
static void *address(lie_cache_pool *p,const block *b) {
    return (void*)((uintptr_t)p->segments[b->segment].data+(uintptr_t)b->offset);
}
static int busy(const block *b) {return b->requested || b->pending || b->retiring || b->uses;}
static uint32_t vacant(lie_cache_pool *p) {
    for(uint32_t i=1;i<=p->options.max_blocks;++i)if(!p->blocks[i].bytes)return i;
    return 0;
}
static int earlier(lie_cache_pool *p,uint32_t a,uint32_t b) {
    if(!b)return 1;
    block *x=p->blocks+a,*y=p->blocks+b;segment *sx=p->segments+x->segment,*sy=p->segments+y->segment;
    uintptr_t qx=p->queues?p->queues[sx->queue].key:0,qy=p->queues?p->queues[sy->queue].key:0;
    if(qx!=qy)return qx<qy;
    if(x->bytes!=y->bytes)return x->bytes<y->bytes;
    if(sx->registration!=sy->registration)return sx->registration<sy->registration;
    return (uintptr_t)address(p,x)<(uintptr_t)address(p,y);
}
static uint32_t queue_index(lie_cache_pool *p,uintptr_t key,uint32_t create) {
    if(!p->queues)return key==0?0:NONE;
    for(uint32_t i=0;i<p->queue_count;++i)if(p->queues[i].key==key)return i;
    if(!create || p->queue_count==p->max_queues)return NONE;
    uint32_t i=p->queue_count++;p->queues[i]=(queue){.key=key};return i;
}
static uint32_t find(lie_cache_pool *p,lie_cache_buffer v) {
    for(uint32_t i=1;i<=p->options.max_blocks;++i)
        if(p->blocks[i].requested==v.bytes && v.bytes && address(p,p->blocks+i)==v.data)return i;
    return 0;
}
static void free_block(lie_cache_pool *p,uint32_t found) {
    block *b=p->blocks+found;
    if(b->previous && !busy(p->blocks+b->previous)) {
        uint32_t old=b->previous;block *previous=p->blocks+old;
        b->offset=previous->offset;b->bytes+=previous->bytes;b->previous=previous->previous;
        if(b->previous)p->blocks[b->previous].next=found;
        *previous=(block){0};--p->status.blocks;
    }
    if(b->next && !busy(p->blocks+b->next)) {
        uint32_t old=b->next;block *next=p->blocks+old;b->bytes+=next->bytes;b->next=next->next;
        if(b->next)p->blocks[b->next].previous=found;
        *next=(block){0};--p->status.blocks;
    }
}
static lie_status process_events(lie_cache_pool *p,uint32_t wait,lie_error *e) {
    if(p->private_active)return wait?fail(e,LIE_INVALID,"Cannot wait allocator events during graph capture"):LIE_OK;
    for(uint32_t i=1;i<=p->options.max_blocks;++i)if(p->blocks[i].deferred) {
        block *b=p->blocks+i;uint32_t qi=p->segments[b->segment].queue;
        lie_cache_buffer v={address(p,b),b->requested};b->deferred=0;
        lie_status s=retire_locked(p,qi,v,e);if(s!=LIE_OK) {b->deferred=1;return s;}
    }
    if(!p->queues)return LIE_OK;
    for(uint32_t qi=0;qi<p->queue_count;++qi) {
        queue *q=p->queues+qi;
        while(q->head) {
            uint32_t slot=q->head;pending_event *v=p->pending+slot;block *b=p->blocks+v->block;
            /* Failed free insertion retains its allocation loan. Its caller
             * must retry retirement before any event slot can be returned. */
            if(b->retiring) {
                if(wait)return fail(e,LIE_INVALID,"Cache pool has an unfinished cross-queue retirement");
                break;
            }
            if(!v->recorded) {p->status.failed=1;return fail(e,LIE_BACKEND_FAILED,"Unrecorded native cache event retained");}
            lie_status s=LIE_OK;
            if(!v->ready) {
                if(wait) {s=p->events.wait(p->context,v->event,e);if(s==LIE_OK)v->ready=1;}
                else s=p->events.poll(p->context,v->event,&v->ready,e);
                if(s!=LIE_OK || v->ready>1) {
                    p->status.failed=1;return s!=LIE_OK?s:fail(e,LIE_BACKEND_FAILED,"Invalid native cache event readiness");
                }
                if(!v->ready)break;
            }
            s=p->events.release(p->context,&v->event,e);
            if(s!=LIE_OK || v->event) {
                p->status.failed=1;return s!=LIE_OK?s:fail(e,LIE_BACKEND_FAILED,"Native cache event release retained its handle");
            }
            q->head=v->next;if(!q->head)q->tail=0;
            uint32_t bi=v->block;--b->pending;*v=(pending_event){.next=p->event_free};
            p->event_free=slot;++p->free_events;
            if(!b->pending && !b->requested)free_block(p,bi);
        }
    }
    return LIE_OK;
}
static lie_status empty_domain(lie_cache_pool *p,uint32_t domain,uint32_t small,lie_error *e) {
    for(;;) {
        uint32_t best=0;
        for(uint32_t i=1;i<=p->options.max_blocks;++i) {
            block *b=p->blocks+i;
            if(b->bytes && !busy(b) && !b->previous && !b->next &&
               p->segments[b->segment].small==small && p->segments[b->segment].private_slot==domain && earlier(p,i,best))best=i;
        }
        if(!best)break;
        block *b=p->blocks+best;segment *s=p->segments+b->segment;
        lie_status r=p->ops.release(p->context,(lie_cache_buffer){s->data,s->bytes},e);
        if(r!=LIE_OK) {p->status.failed=1;return r;}
        p->status.reserved_bytes-=s->bytes;--p->status.segments;--p->status.blocks;*s=(segment){0};*b=(block){0};
    }
    return LIE_OK;
}
static lie_status empty_locked(lie_cache_pool *p,lie_error *e) {
    if(p->private_active)return fail(e,LIE_INVALID,"Cannot release cache segments during graph capture");
    lie_status s=process_events(p,1,e);if(s!=LIE_OK)return s;
    s=empty_domain(p,0,0,e);if(s!=LIE_OK)return s;
    s=empty_domain(p,0,1,e);if(s!=LIE_OK)return s;
    uint64_t last=0;
    for(;;) {
        uint32_t next=NONE;uint64_t generation=UINT64_MAX;
        for(uint32_t i=0;i<PRIVATE_LIMIT;++i) {
            private_pool *q=p->private_pools+i;
            if(!q->references && q->generation>last && (next==NONE || q->generation<generation)) {next=i;generation=q->generation;}
        }
        if(next==NONE)break;
        s=empty_domain(p,next+1,1,e);if(s!=LIE_OK)return s;
        s=empty_domain(p,next+1,0,e);if(s!=LIE_OK)return s;last=generation;
    }
    return LIE_OK;
}
lie_status lie_cache_pool_metadata(const lie_cache_pool_options *o,uint64_t *out,lie_error *e) {
    if(!o || !out || o->abi_version!=LIE_CACHE_POOL_ABI || o->struct_bytes!=sizeof(*o) || !o->budget_bytes ||
       !o->max_blocks || o->max_blocks>65536 || !o->max_segments || o->max_segments>o->max_blocks)
        return fail(e,LIE_INVALID,"Invalid cache pool metadata geometry");
    *out=sizeof(lie_cache_pool)+((uint64_t)o->max_blocks+1)*sizeof(block)+((uint64_t)o->max_segments+1)*sizeof(segment);
    return LIE_OK;
}
lie_status lie_cache_pool_metadata_queued(const lie_cache_pool_options *o,uint32_t queues,uint32_t events,uint64_t *out,lie_error *e) {
    if(!out || !queues || queues>64 || !events || events>1048576)
        return fail(e,LIE_INVALID,"Invalid native cache queue/event envelope");
    uint64_t bytes;lie_status s=lie_cache_pool_metadata(o,&bytes,e);if(s!=LIE_OK)return s;
    bytes+=(uint64_t)queues*sizeof(queue)+((uint64_t)events+1)*sizeof(pending_event);
    if(bytes>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Native cache queue metadata exceeds address space");
    *out=bytes;return LIE_OK;
}
static lie_status create(const lie_cache_pool_options *o,const lie_cache_pool_ops *ops,void *context,
    const lie_cache_pool_events *events,uintptr_t primary,uint32_t nq,uint32_t ne,lie_cache_pool **out,lie_error *e) {
    if(!ops || !out || *out || ops->abi_version!=LIE_CACHE_POOL_ABI || ops->struct_bytes!=sizeof(*ops) ||
       !ops->allocate || !ops->release || !ops->drain)
        return fail(e,LIE_INVALID,"Invalid cache pool callbacks or destination");
    uint64_t metadata;lie_status s=events?lie_cache_pool_metadata_queued(o,nq,ne,&metadata,e):lie_cache_pool_metadata(o,&metadata,e);
    if(s!=LIE_OK)return s;
    if(events && (events->abi_version!=1 || events->struct_bytes!=sizeof(*events) ||
       !events->record || !events->poll || !events->wait || !events->release))
        return fail(e,LIE_INVALID,"Invalid native cache event backend");
    lie_cache_pool *p=calloc(1,sizeof(*p));
    if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate cache pool metadata");
    p->blocks=calloc((size_t)o->max_blocks+1,sizeof(*p->blocks));
    p->segments=calloc((size_t)o->max_segments+1,sizeof(*p->segments));
    if(events) {p->queues=calloc(nq,sizeof(*p->queues));p->pending=calloc((size_t)ne+1,sizeof(*p->pending));}
    if(!p->blocks || !p->segments || (events && (!p->queues || !p->pending)))goto allocation;
    pthread_mutexattr_t attr;
    if(pthread_mutexattr_init(&attr))goto synchronization;
    if(pthread_mutexattr_settype(&attr,PTHREAD_MUTEX_RECURSIVE)) {pthread_mutexattr_destroy(&attr);goto synchronization;}
    int error=pthread_mutex_init(&p->mutex,&attr);pthread_mutexattr_destroy(&attr);if(error)goto synchronization;
    p->owner=pthread_self();p->options=*o;p->ops=*ops;p->context=context;
    if(events) {
        p->events=*events;p->max_queues=nq;p->max_events=ne;p->queue_count=1;
        p->queues[0].key=primary;p->event_free=1;p->free_events=ne;
        for(uint32_t i=1;i<=ne;++i)p->pending[i].next=i<ne?i+1:0;
    }
    *out=p;return LIE_OK;
synchronization:s=fail(e,LIE_BACKEND_FAILED,"Cannot initialize native cache pool lock");goto cleanup;
allocation:s=fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate cache pool tables");
cleanup:free(p->pending);free(p->queues);free(p->blocks);free(p->segments);free(p);return s;
}
lie_status lie_cache_pool_create(const lie_cache_pool_options *o,const lie_cache_pool_ops *ops,void *context,lie_cache_pool **out,lie_error *e) {
    return create(o,ops,context,NULL,0,0,0,out,e);
}
lie_status lie_cache_pool_create_queued(const lie_cache_pool_options *o,const lie_cache_pool_ops *ops,void *context,
    const lie_cache_pool_events *events,uintptr_t primary,uint32_t nq,uint32_t ne,lie_cache_pool **out,lie_error *e) {
    if(!events)return fail(e,LIE_INVALID,"Missing native cache event backend");
    return create(o,ops,context,events,primary,nq,ne,out,e);
}
static lie_status allocate_locked(lie_cache_pool *p,uint32_t qi,uint64_t bytes,void **out,lie_error *e) {
    if(!out || *out || !bytes || bytes>SIZE_MAX-511 || bytes>UINT64_MAX-2*MIB)
        return fail(e,LIE_INVALID,"Invalid cache pool request");
    lie_status r=process_events(p,0,e);if(r!=LIE_OK)return r;
    uint64_t rounded=(bytes+511)&~UINT64_C(511);uint32_t small=rounded<=MIB,best=0;
    uint32_t domain=p->private_active && qi==p->private_queue?p->private_active:0;
    for(uint32_t i=1;i<=p->options.max_blocks;++i) {
        block *b=p->blocks+i;segment *s=p->segments+b->segment;
        if(b->bytes && !busy(b) && b->bytes>=rounded && s->small==small && s->queue==qi &&
           s->private_slot==domain && earlier(p,i,best))best=i;
    }
    if(!best) {
        if(p->registration==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Native cache registration counter exhausted");
        uint64_t n=small?2*MIB:(rounded<10*MIB?20*MIB:((rounded+2*MIB-1)/(2*MIB))*(2*MIB));
        if(n>p->options.budget_bytes-p->status.reserved_bytes)
            return fail(e,LIE_RESOURCE_LIMIT,"Cache pool segment exceeds byte budget");
        uint32_t sid=0;
        for(uint32_t i=1;i<=p->options.max_segments;++i)if(!p->segments[i].data) {sid=i;break;}
        best=vacant(p);if(!sid || !best)return fail(e,LIE_RESOURCE_LIMIT,"Cache pool metadata capacity exhausted");
        void *data=NULL;r=p->ops.allocate(p->context,n,&data,e);
        if(r==LIE_RESOURCE_LIMIT && !data) {
            if(p->private_active)return r;
            r=empty_locked(p,e);if(r!=LIE_OK)return r;
            r=p->ops.allocate(p->context,n,&data,e);
            if(r==LIE_RESOURCE_LIMIT && !data)return r;
            sid=0;for(uint32_t i=1;i<=p->options.max_segments;++i)if(!p->segments[i].data) {sid=i;break;}
            best=vacant(p);
        }
        if(data) {
            p->segments[sid]=(segment){.data=data,.bytes=n,.registration=p->registration++,.small=small,.queue=qi,.private_slot=domain};
            p->blocks[best]=(block){.bytes=n,.segment=sid};
            p->status.reserved_bytes+=n;++p->status.segments;++p->status.blocks;
            if(p->status.reserved_bytes>p->status.peak_reserved_bytes)p->status.peak_reserved_bytes=p->status.reserved_bytes;
        }
        if(r!=LIE_OK || !data || (uintptr_t)data%16 || n>UINTPTR_MAX-(uintptr_t)data) {
            p->status.failed=1;return fail(e,LIE_BACKEND_FAILED,"Cache pool raw allocation failed; segment retained");
        }
    }
    block *b=p->blocks+best;uint64_t remaining=b->bytes-rounded;
    if(small?remaining>=512:remaining>MIB) {
        uint32_t next=vacant(p);if(!next)return fail(e,LIE_RESOURCE_LIMIT,"Cache pool split metadata exhausted");
        p->blocks[next]=(block){.offset=b->offset+rounded,.bytes=remaining,.segment=b->segment,.previous=best,.next=b->next};
        if(b->next)p->blocks[b->next].previous=next;
        b->next=next;b->bytes=rounded;++p->status.blocks;
    }
    b->requested=bytes;p->status.allocated_bytes+=b->bytes;p->status.requested_bytes+=bytes;*out=address(p,b);return LIE_OK;
}
lie_status lie_cache_pool_allocate(lie_cache_pool *p,uint64_t bytes,void **out,lie_error *e) {
    lie_status s=enter(p,0,0,e);if(s!=LIE_OK)return s;
    return leave(p,allocate_locked(p,0,bytes,out,e));
}
lie_status lie_cache_pool_allocate_queue(lie_cache_pool *p,uintptr_t key,uint64_t bytes,void **out,lie_error *e) {
    lie_status s=enter(p,1,0,e);if(s!=LIE_OK)return s;
    if(!p->queues)return leave(p,fail(e,LIE_UNSUPPORTED,"Cache pool has no queued profile"));
    uint32_t qi=queue_index(p,key,1);
    if(qi==NONE)return leave(p,fail(e,LIE_RESOURCE_LIMIT,"Native cache queue admission exhausted"));
    return leave(p,allocate_locked(p,qi,bytes,out,e));
}
lie_status lie_cache_pool_record_stream(lie_cache_pool *p,lie_cache_buffer v,uintptr_t key,lie_error *e) {
    lie_status s=enter(p,1,0,e);if(s!=LIE_OK)return s;
    if(!p->queues)return leave(p,fail(e,LIE_UNSUPPORTED,"Cache pool has no queued profile"));
    uint32_t bi=find(p,v);
    if(!bi || p->blocks[bi].retiring || p->blocks[bi].deferred)return leave(p,fail(e,LIE_INVALID,"Invalid native cache record_stream loan"));
    uint32_t qi=queue_index(p,key,1);
    if(qi==NONE)return leave(p,fail(e,LIE_RESOURCE_LIMIT,"Native cache record_stream queues exhausted"));
    if(qi!=p->segments[p->blocks[bi].segment].queue) {
        block *b=p->blocks+bi;uint64_t use=UINT64_C(1)<<qi;
        if(p->private_active && !(b->uses&use))b->capture_uses|=use;
        b->uses|=use;
    }
    return leave(p,LIE_OK);
}
static lie_status retire_locked(lie_cache_pool *p,uint32_t qi,lie_cache_buffer v,lie_error *e) {
    uint32_t bi=find(p,v);
    if(!bi || p->segments[p->blocks[bi].segment].queue!=qi)
        return fail(e,LIE_INVALID,"Invalid cache pool allocation loan or origin queue");
    block *b=p->blocks+bi;
    if(b->deferred)return fail(e,LIE_INVALID,"Cache allocation already belongs to deferred retirement");
    if(p->private_active && b->uses) {b->deferred=1;return LIE_OK;}
    if(b->uses && !b->retiring) {
        uint32_t count=0;for(uint32_t q=0;q<p->queue_count;++q)count+=(b->uses>>q)&1u;
        if(count>p->free_events)return fail(e,LIE_RESOURCE_LIMIT,"Native cache delayed-free event admission exhausted");
        b->retiring=1;
        for(uint32_t q=0;q<p->queue_count;++q)if((b->uses>>q)&1u) {
            uint32_t slot=p->event_free;pending_event *event=p->pending+slot;
            p->event_free=event->next;--p->free_events;
            *event=(pending_event){.block=bi,.queue=q,.block_next=b->first_event};b->first_event=slot;
            queue *queue=p->queues+q;if(queue->tail)p->pending[queue->tail].next=slot;else queue->head=slot;
            queue->tail=slot;++b->pending;
        }
    }
    if(b->retiring) {
        for(uint32_t slot=b->first_event;slot;slot=p->pending[slot].block_next) {
            pending_event *event=p->pending+slot;
            if(event->recorded)continue;
            lie_status s=p->events.record(p->context,p->queues[event->queue].key,&event->event,e);
            if(s!=LIE_OK || !event->event) {
                p->status.failed=1;return s!=LIE_OK?s:fail(e,LIE_BACKEND_FAILED,"Native cache event recording returned no handle");
            }
            event->recorded=1;
        }
    }
    p->status.allocated_bytes-=b->bytes;p->status.requested_bytes-=b->requested;
    b->requested=0;b->uses=0;b->retiring=0;b->first_event=0;
    if(!b->pending)free_block(p,bi);
    return LIE_OK;
}
lie_status lie_cache_pool_retire(lie_cache_pool *p,lie_cache_buffer v,lie_error *e) {
    lie_status s=enter(p,0,1,e);if(s!=LIE_OK)return s;return leave(p,retire_locked(p,0,v,e));
}
lie_status lie_cache_pool_retire_origin(lie_cache_pool *p,lie_cache_buffer v,lie_error *e) {
    lie_status s=enter(p,0,1,e);if(s!=LIE_OK)return s;
    uint32_t bi=find(p,v);if(!bi)return leave(p,fail(e,LIE_INVALID,"Unknown cache allocation origin"));
    return leave(p,retire_locked(p,p->segments[p->blocks[bi].segment].queue,v,e));
}
lie_status lie_cache_pool_retire_queue(lie_cache_pool *p,uintptr_t key,lie_cache_buffer v,lie_error *e) {
    lie_status s=enter(p,1,1,e);if(s!=LIE_OK)return s;uint32_t qi=queue_index(p,key,0);
    if(!p->queues || qi==NONE)return leave(p,fail(e,LIE_INVALID,"Unknown native cache retirement queue"));
    return leave(p,retire_locked(p,qi,v,e));
}
lie_status lie_cache_pool_pin_workers(lie_cache_pool *p,lie_error *e) {
    lie_status s=enter(p,0,0,e);if(s!=LIE_OK)return s;
    if(!p->queues)return leave(p,fail(e,LIE_UNSUPPORTED,"Cache pool has no worker-capable queued profile"));
    if(p->private_active)return leave(p,fail(e,LIE_INVALID,"Graph capture excludes new preparation worker borrows"));
    if(p->worker_borrows==UINT32_MAX)return leave(p,fail(e,LIE_RESOURCE_LIMIT,"Cache pool worker borrows exhausted"));
    ++p->worker_borrows;return leave(p,LIE_OK);
}
lie_status lie_cache_pool_unpin_workers(lie_cache_pool *p,lie_error *e) {
    lie_status s=enter(p,0,1,e);if(s!=LIE_OK)return s;
    if(!p->worker_borrows)return leave(p,fail(e,LIE_INVALID,"Cache pool has no worker borrow"));
    --p->worker_borrows;return leave(p,LIE_OK);
}
lie_status lie_cache_pool_empty(lie_cache_pool *p,lie_error *e) {
    lie_status s=enter(p,0,1,e);if(s!=LIE_OK)return s;return leave(p,empty_locked(p,e));
}
lie_status lie_cache_pool_snapshot(lie_cache_pool *p,lie_cache_pool_status *out,lie_error *e) {
    lie_status s=enter(p,0,1,e);if(s!=LIE_OK)return s;
    if(!out)return leave(p,fail(e,LIE_INVALID,"Missing cache pool status"));
    *out=p->status;return leave(p,LIE_OK);
}
lie_status lie_cache_pool_snapshot_queues(lie_cache_pool *p,lie_cache_pool_queue_status *out,lie_error *e) {
    lie_status s=enter(p,0,1,e);if(s!=LIE_OK)return s;
    if(!out)return leave(p,fail(e,LIE_INVALID,"Missing native cache queue status"));
    uint32_t retiring=0;for(uint32_t i=1;i<=p->options.max_blocks;++i)retiring+=p->blocks[i].retiring || p->blocks[i].deferred;
    *out=(lie_cache_pool_queue_status){p->queue_count,p->worker_borrows,p->max_events-p->free_events,retiring};
    return leave(p,LIE_OK);
}
lie_status lie_cache_pool_close(lie_cache_pool **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing cache pool handle");
    lie_cache_pool *p=*out;if(!p)return LIE_OK;lie_status s=enter(p,0,1,e);if(s!=LIE_OK)return s;
    if(p->private_active)return leave(p,fail(e,LIE_INVALID,"Cache pool still has an active graph capture"));
    for(uint32_t i=0;i<PRIVATE_LIMIT;++i)if(p->private_pools[i].handle || p->private_pools[i].references)
        return leave(p,fail(e,LIE_INVALID,"Cache pool still has graph-private consumers"));
    if(p->worker_borrows)return leave(p,fail(e,LIE_INVALID,"Cache pool still has worker loans"));
    for(uint32_t i=1;i<=p->options.max_blocks;++i)if(p->blocks[i].requested && !p->blocks[i].deferred)
        return leave(p,fail(e,LIE_INVALID,"Cache pool still has public allocation loans"));
    s=process_events(p,0,e);if(s!=LIE_OK)return leave(p,s);
    s=p->ops.drain(p->context,e);
    if(s!=LIE_OK) {p->status.failed=1;return leave(p,s);}
    s=empty_locked(p,e);if(s!=LIE_OK)return leave(p,s);
    pthread_mutex_unlock(&p->mutex);pthread_mutex_destroy(&p->mutex);
    free(p->pending);free(p->queues);free(p->blocks);free(p->segments);free(p);*out=NULL;return LIE_OK;
}
static private_pool *private_ticket(lie_cache_pool *p,lie_cache_pool_private_ticket ticket) {
    if(ticket.owner!=p || ticket.slot>=PRIVATE_LIMIT || !ticket.generation)return NULL;
    private_pool *q=p->private_pools+ticket.slot;
    return q->handle && q->generation==ticket.generation?q:NULL;
}
lie_status lie_cache_pool_private_open(lie_cache_pool *p,lie_cache_pool_private_ticket *out,lie_error *e) {
    lie_status s=enter(p,0,0,e);if(s!=LIE_OK)return s;
    if(!out || out->owner || out->generation || out->slot || !p->queues || p->private_active || p->worker_borrows)
        return leave(p,fail(e,LIE_INVALID,"Graph-private pool requires an empty output and idle queued creator"));
    if(p->private_generation==UINT64_MAX)return leave(p,fail(e,LIE_RESOURCE_LIMIT,"Graph-private identity counter exhausted"));
    for(uint32_t i=0;i<PRIVATE_LIMIT;++i) {
        private_pool *q=p->private_pools+i;if(q->handle || q->references)continue;
        uint32_t retained=0;
        for(uint32_t j=1;j<=p->options.max_segments;++j)retained|=p->segments[j].data && p->segments[j].private_slot==i+1;
        if(retained)continue;
        *q=(private_pool){.generation=++p->private_generation,.handle=1};
        *out=(lie_cache_pool_private_ticket){p,q->generation,i};return leave(p,LIE_OK);
    }
    return leave(p,fail(e,LIE_RESOURCE_LIMIT,"Graph-private metadata registry exhausted"));
}
lie_status lie_cache_pool_private_begin(lie_cache_pool *p,lie_cache_pool_private_ticket ticket,uintptr_t key,lie_error *e) {
    lie_status s=enter(p,0,0,e);if(s!=LIE_OK)return s;private_pool *q=private_ticket(p,ticket);
    if(!q || !key || p->private_active || p->worker_borrows)
        return leave(p,fail(e,LIE_INVALID,"Invalid or overlapping graph-private allocation scope"));
    if(q->references==UINT32_MAX)return leave(p,fail(e,LIE_RESOURCE_LIMIT,"Graph-private references exhausted"));
    uint32_t qi=queue_index(p,key,1);if(qi==NONE)return leave(p,fail(e,LIE_RESOURCE_LIMIT,"Graph capture queue admission exhausted"));
    ++q->references;p->private_active=ticket.slot+1;p->private_queue=qi;return leave(p,LIE_OK);
}
lie_status lie_cache_pool_private_end(lie_cache_pool *p,lie_cache_pool_private_ticket ticket,lie_error *e) {
    lie_status s=enter(p,0,1,e);if(s!=LIE_OK)return s;
    if(!private_ticket(p,ticket) || p->private_active!=ticket.slot+1)
        return leave(p,fail(e,LIE_INVALID,"Graph-private scope does not belong to this capture"));
    for(uint32_t i=1;i<=p->options.max_blocks;++i) {
        block *b=p->blocks+i;b->uses&=~b->capture_uses;b->capture_uses=0;
    }
    p->private_active=0;p->private_queue=0;return leave(p,LIE_OK);
}
lie_status lie_cache_pool_private_release(lie_cache_pool *p,lie_cache_pool_private_ticket ticket,lie_error *e) {
    lie_status s=enter(p,0,1,e);if(s!=LIE_OK)return s;private_pool *q=private_ticket(p,ticket);
    if(!q || !q->references || p->private_active)
        return leave(p,fail(e,LIE_INVALID,"Graph-private reference is absent or capture remains active"));
    --q->references;return leave(p,LIE_OK);
}
lie_status lie_cache_pool_private_close(lie_cache_pool *p,lie_cache_pool_private_ticket *ticket,lie_error *e) {
    lie_status s=enter(p,0,1,e);if(s!=LIE_OK)return s;
    private_pool *q=ticket?private_ticket(p,*ticket):NULL;
    if(!q || q->references || p->private_active)
        return leave(p,fail(e,LIE_INVALID,"Graph-private handle retains captures or references"));
    q->handle=0;*ticket=(lie_cache_pool_private_ticket){0};return leave(p,LIE_OK);
}
lie_status lie_cache_pool_private_snapshot(lie_cache_pool *p,lie_cache_pool_private_state *out,lie_error *e) {
    lie_status s=enter(p,0,1,e);if(s!=LIE_OK)return s;
    if(!out)return leave(p,fail(e,LIE_INVALID,"Missing graph-private pool snapshot"));
    lie_cache_pool_private_state state={.active_scopes=p->private_active!=0};
    for(uint32_t i=0;i<PRIVATE_LIMIT;++i) {
        state.handles+=p->private_pools[i].handle;
        if(p->private_pools[i].references>UINT32_MAX-state.graph_references)
            return leave(p,fail(e,LIE_RESOURCE_LIMIT,"Graph-private reference accounting overflows"));
        state.graph_references+=p->private_pools[i].references;
    }
    for(uint32_t i=1;i<=p->options.max_segments;++i)if(p->segments[i].data && p->segments[i].private_slot) {
        ++state.private_segments;state.private_reserved_bytes+=p->segments[i].bytes;
    }
    *out=state;return leave(p,LIE_OK);
}
