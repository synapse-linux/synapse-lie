/* SPDX-License-Identifier: MIT */
#include "lie/table_pages_io.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
struct lie_table_pages_io {
    pthread_t owner;const lie_table_page_range *ranges;uint32_t count;
    lie_table_page_sizes pages;lie_io *queue;lie_io_pool *pool;
    lie_io_ticket ticket;lie_table_pages_io_state state;uint32_t borrowed,invoked;
    void *scratch;atomic_uint_fast64_t live_scratch;
};
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static int span(const void *p,size_t n,size_t a) {uintptr_t x=(uintptr_t)p;return x && !(x%a) && n<=UINTPTR_MAX-x;}
static int overlap(const void *a,size_t n,const void *b,size_t m) {uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return n && m && (x<=y?y-x<n:x-y<m);}
static lie_status owner(lie_table_pages_io *p,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing table page startup owner");
    return pthread_equal(p->owner,pthread_self())?LIE_OK:fail(e,LIE_WRONG_OWNER,"Table page startup belongs to another creator");
}
lie_status lie_table_pages_io_plan(const lie_table_page_sizes *shape,lie_table_pages_io_sizes *out,lie_error *e) {
    if(!span(shape,sizeof(*shape),_Alignof(lie_table_page_sizes)) ||
       !span(out,sizeof(*out),_Alignof(lie_table_pages_io_sizes)) || overlap(shape,sizeof(*shape),out,sizeof(*out)))
        return fail(e,LIE_INVALID,"Missing or aliased table page startup plan");
    lie_table_page_sizes checked=*shape;checked.readers=0;checked.scratch_bytes=0;
    lie_status r=lie_table_pages_shape_finish(&checked,shape->readers,e);if(r!=LIE_OK)return r;
    if(checked.scratch_bytes!=shape->scratch_bytes)return fail(e,LIE_INVALID,"Inconsistent table page startup shape");
    lie_io_pool_options o={shape->readers,UINT64_MAX};size_t pool;
    r=lie_io_pool_plan_sized(&o,shape->jobs,&pool,e);if(r!=LIE_OK)return r;
    lie_table_pages_io_sizes s={.metadata_bytes=sizeof(lie_table_pages_io),.scratch_bytes=shape->scratch_bytes,
        .worker_stack_bytes=(uint64_t)shape->readers*LIE_IO_WORKER_STACK_BYTES};
    if(pool>UINT64_MAX-s.metadata_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Table page startup metadata overflows");
    s.metadata_bytes+=pool;
    if(s.scratch_bytes>UINT64_MAX-s.metadata_bytes || s.worker_stack_bytes>UINT64_MAX-s.metadata_bytes-s.scratch_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Table page startup envelope overflows");
    s.total_bytes=s.metadata_bytes+s.scratch_bytes+s.worker_stack_bytes;*out=s;return LIE_OK;
}
lie_status lie_table_pages_io_create(const lie_table_page_range *ranges,uint32_t count,uint32_t readers,lie_io *queue,
    uint64_t budget,lie_table_pages_io **out,lie_error *e) {
    if(!span(out,sizeof(*out),_Alignof(lie_table_pages_io *)) || *out || !queue || !lie_io_is_owner(queue) || !lie_io_notice(queue))
        return fail(e,LIE_INVALID,"Invalid notified table page startup construction");
    lie_table_page_sizes shape;lie_status r=lie_table_pages_plan(ranges,count,readers,&shape,e);if(r!=LIE_OK)return r;
    if(overlap(out,sizeof(*out),ranges,(size_t)count*sizeof(*ranges)))
        return fail(e,LIE_INVALID,"Table page owner output overlaps borrowed descriptors");
    for(uint32_t i=0;i<count;++i)if(overlap(out,sizeof(*out),ranges[i].data,ranges[i].bytes) ||
        overlap(out,sizeof(*out),ranges[i].mapping,lie_weight_mapping_storage()))
        return fail(e,LIE_INVALID,"Table page owner output overlaps its mapping loan");
    lie_table_pages_io_sizes s;r=lie_table_pages_io_plan(&shape,&s,e);if(r!=LIE_OK)return r;
    if(s.total_bytes>budget)return fail(e,LIE_RESOURCE_LIMIT,"Table page startup exceeds admitted envelope");
    lie_io_state q;if(lie_io_snapshot(queue,&q)!=LIE_IO_OK || q.stopping || q.argument_bytes<sizeof(lie_table_pages_io *))
        return fail(e,LIE_INVALID,"Table page startup queue cannot retain its descriptor");
    if(overlap(out,sizeof(*out),queue,q.storage_bytes) || overlap(out,sizeof(*out),lie_io_notice(queue),lie_wake_storage()))
        return fail(e,LIE_INVALID,"Table page owner output overlaps its borrowed queue or notice");
    lie_table_pages_io *p=calloc(1,sizeof(*p));if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate table page startup owner");
    p->owner=pthread_self();p->ranges=ranges;p->count=count;p->pages=shape;p->queue=queue;atomic_init(&p->live_scratch,0);
    lie_io_pool_options pool={shape.readers,s.metadata_bytes-sizeof(*p)};
    r=lie_io_pool_create_sized(&pool,shape.jobs,lie_io_notice(queue),&p->pool,e);
    if(r!=LIE_OK) {free(p);return r;}*out=p;return LIE_OK;
}
static lie_status read_pages(const lie_io_task *task,void *copy,size_t bytes,lie_error *e) {
    (void)task;if(bytes!=sizeof(lie_table_pages_io *))return fail(e,LIE_INVALID,"Invalid table page startup descriptor");
    lie_table_pages_io *p=*(lie_table_pages_io **)copy;
    lie_status r=lie_table_pages_prefetch(p->ranges,p->count,p->pages.readers,p->scratch,p->pages.scratch_bytes,
                                        lie_io_pool_batch(p->pool),e);
    free(p->scratch);p->scratch=NULL;atomic_store_explicit(&p->live_scratch,0,memory_order_release);return r;
}
lie_status lie_table_pages_io_start(lie_table_pages_io *p,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(p->state.started)return fail(e,LIE_INVALID,"Table page startup cannot be repeated");
    lie_io_state q;if(lie_io_snapshot(p->queue,&q)!=LIE_IO_OK || q.stopping)
        return fail(e,LIE_BACKEND_FAILED,"Table page startup queue is stopping");
    if(q.capacity==q.queued+q.running+q.ready+q.borrowed)return fail(e,LIE_RESOURCE_LIMIT,"Table page startup queue has no admission");
    p->scratch=malloc(p->pages.scratch_bytes);if(!p->scratch)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate admitted table page buffers");
    atomic_store_explicit(&p->live_scratch,p->pages.scratch_bytes,memory_order_release);
    lie_io_status submitted=lie_io_submit(p->queue,read_pages,&p,sizeof(p),&p->ticket);
    if(submitted!=LIE_IO_OK) {free(p->scratch);p->scratch=NULL;atomic_store_explicit(&p->live_scratch,0,memory_order_release);
        return fail(e,LIE_BACKEND_FAILED,"Cannot submit admitted table page startup");}
    p->state.started=1;p->state.pending=1;return LIE_OK;
}
lie_status lie_table_pages_io_step(lie_table_pages_io *p,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;
    if(p->state.pending) {
        if(!p->borrowed) {
            lie_io_result result;lie_io_status q=lie_io_take_ticket(p->queue,p->ticket,&result);
            if(q==LIE_IO_WOULD_BLOCK)return LIE_OK;
            if(q!=LIE_IO_OK)return fail(e,LIE_BACKEND_FAILED,"Cannot consume named table page startup result");
            p->state.status=result.cancelled?LIE_CANCELLED:result.status;p->state.error=result.error;
            p->borrowed=1;p->invoked=result.invoked;
        }
        if(lie_io_release(p->queue,p->ticket)!=LIE_IO_OK)return fail(e,LIE_BACKEND_FAILED,"Cannot release table page startup result");
        /* A cancelled queued descriptor never invoked the callback. */
        if(!p->invoked) {free(p->scratch);p->scratch=NULL;atomic_store_explicit(&p->live_scratch,0,memory_order_release);}
        p->borrowed=0;p->state.pending=0;p->state.retiring=1;
    }
    if(p->state.retiring) {
        r=lie_io_pool_close(&p->pool,e);if(r==LIE_INVALID)return LIE_OK;if(r!=LIE_OK)return r;
        p->state.retiring=0;p->state.done=1;
    }
    return LIE_OK;
}
lie_status lie_table_pages_io_snapshot(lie_table_pages_io *p,lie_table_pages_io_state *out,lie_error *e) {
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;if(!out)return fail(e,LIE_INVALID,"Missing table page startup snapshot");
    *out=p->state;out->live_scratch_bytes=atomic_load_explicit(&p->live_scratch,memory_order_acquire);return LIE_OK;
}
lie_status lie_table_pages_io_close(lie_table_pages_io **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing table page startup handle");
    lie_table_pages_io *p=*out;if(!p)return LIE_OK;
    lie_status r=owner(p,e);if(r!=LIE_OK)return r;r=lie_table_pages_io_step(p,e);if(r!=LIE_OK)return r;
    if(p->state.pending || p->state.retiring)return fail(e,LIE_INVALID,"Table page startup still retains actual reads or workers");
    if(p->pool) {r=lie_io_pool_close(&p->pool,e);if(r!=LIE_OK)return r;}
    free(p);*out=NULL;return LIE_OK;
}
