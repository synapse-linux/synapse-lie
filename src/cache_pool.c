/* SPDX-License-Identifier: MIT */
/* Independent C17 single-queue ownership implementing the native allocator
 * algorithms documented by PyTorch9186a08b2c. Read-only source/license/pin in
 * third_party/pytorch-9186a08b2c-caching; no Torch types or dependency here. */
#include "lie/cache_pool.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#define MIB UINT64_C(1048576)
typedef struct { uint64_t offset,bytes,requested;uint32_t segment,previous,next; } block;
typedef struct { void *data;uint64_t bytes;uint32_t small; } segment;
struct lie_cache_pool {
    pthread_t owner;lie_cache_pool_options options;lie_cache_pool_ops ops;void *context;
    lie_cache_pool_status status;block *blocks;segment *segments;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return s; }
static lie_status check(lie_cache_pool *p,int failed,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing cache pool");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Cache pool belongs to another thread");
    if(p->status.failed && !failed)return fail(e,LIE_BACKEND_FAILED,"Cache pool is poisoned");
    return LIE_OK;
}
static void *address(lie_cache_pool *p,const block *b) { return (void*)((uintptr_t)p->segments[b->segment].data+(uintptr_t)b->offset); }
static uint32_t vacant(lie_cache_pool *p) { for(uint32_t i=1;i<=p->options.max_blocks;++i)if(!p->blocks[i].bytes)return i;return 0; }
static int earlier(lie_cache_pool *p,uint32_t a,uint32_t b) {
    return !b || p->blocks[a].bytes<p->blocks[b].bytes ||
        (p->blocks[a].bytes==p->blocks[b].bytes && (uintptr_t)address(p,&p->blocks[a])<(uintptr_t)address(p,&p->blocks[b]));
}
lie_status lie_cache_pool_metadata(const lie_cache_pool_options *o,uint64_t *out,lie_error *e) {
    if(!o || !out || o->abi_version!=LIE_CACHE_POOL_ABI || o->struct_bytes!=sizeof(*o) || !o->budget_bytes ||
       !o->max_blocks || o->max_blocks>65536 || !o->max_segments || o->max_segments>o->max_blocks)
        return fail(e,LIE_INVALID,"Invalid cache pool metadata geometry");
    *out=sizeof(lie_cache_pool)+((uint64_t)o->max_blocks+1)*sizeof(block)+((uint64_t)o->max_segments+1)*sizeof(segment);return LIE_OK;
}
lie_status lie_cache_pool_create(const lie_cache_pool_options *o,const lie_cache_pool_ops *ops,void *context,lie_cache_pool **out,lie_error *e) {
    if(!o || !ops || !out || *out || o->abi_version!=LIE_CACHE_POOL_ABI || o->struct_bytes!=sizeof(*o) ||
       ops->abi_version!=LIE_CACHE_POOL_ABI || ops->struct_bytes!=sizeof(*ops) || !ops->allocate || !ops->release || !ops->drain ||
       !o->budget_bytes || !o->max_blocks || o->max_blocks>65536 || !o->max_segments || o->max_segments>o->max_blocks)
        return fail(e,LIE_INVALID,"Invalid cache pool geometry or callbacks");
    lie_cache_pool *p=calloc(1,sizeof(*p));if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate cache pool metadata");
    p->blocks=calloc((size_t)o->max_blocks+1,sizeof(*p->blocks));p->segments=calloc((size_t)o->max_segments+1,sizeof(*p->segments));
    if(!p->blocks || !p->segments) { free(p->blocks);free(p->segments);free(p);return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate cache pool tables"); }
    p->owner=pthread_self();p->options=*o;p->ops=*ops;p->context=context;*out=p;return LIE_OK;
}
lie_status lie_cache_pool_allocate(lie_cache_pool *p,uint64_t bytes,void **out,lie_error *e) {
    lie_status r=check(p,0,e);if(r!=LIE_OK)return r;
    if(!out || *out || !bytes || bytes>SIZE_MAX-511 || bytes>UINT64_MAX-2*MIB)return fail(e,LIE_INVALID,"Invalid cache pool request");
    uint64_t rounded=(bytes+511)&~UINT64_C(511);uint32_t small=rounded<=MIB,best=0;
    for(uint32_t i=1;i<=p->options.max_blocks;++i) {
        block *b=&p->blocks[i];if(b->bytes && !b->requested && b->bytes>=rounded && p->segments[b->segment].small==small && earlier(p,i,best))best=i;
    }
    if(!best) {
        uint64_t n=small?2*MIB:(rounded<10*MIB?20*MIB:((rounded+2*MIB-1)/(2*MIB))*(2*MIB));
        if(n>p->options.budget_bytes-p->status.reserved_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Cache pool segment exceeds byte budget");
        uint32_t sid=0;for(uint32_t i=1;i<=p->options.max_segments;++i)if(!p->segments[i].data) { sid=i;break; }
        best=vacant(p);if(!sid || !best)return fail(e,LIE_RESOURCE_LIMIT,"Cache pool metadata capacity exhausted");
        void *data=NULL;r=p->ops.allocate(p->context,n,&data,e);
        /* Default native profile retries one OOM after releasing wholly idle
         * segments. Single-queue retirement needs no cross-stream event wait.
         * Repeated resource exhaustion has no output loan and is recoverable.
         * Any failure returning a pointer still retains ownership below. */
        if(r==LIE_RESOURCE_LIMIT && !data) {
            r=lie_cache_pool_empty(p,e);if(r!=LIE_OK)return r;
            r=p->ops.allocate(p->context,n,&data,e);
            if(r==LIE_RESOURCE_LIMIT && !data)return r;
            sid=0;for(uint32_t i=1;i<=p->options.max_segments;++i)if(!p->segments[i].data) { sid=i;break; }
            best=vacant(p);
        }
        if(data) {
            p->segments[sid]=(segment){data,n,small};p->blocks[best]=(block){0,n,0,sid,0,0};
            p->status.reserved_bytes+=n;++p->status.segments;++p->status.blocks;
            if(p->status.reserved_bytes>p->status.peak_reserved_bytes)p->status.peak_reserved_bytes=p->status.reserved_bytes;
        }
        if(r!=LIE_OK || !data || (uintptr_t)data%16 || n>UINTPTR_MAX-(uintptr_t)data) { p->status.failed=1;return fail(e,LIE_BACKEND_FAILED,"Cache pool raw allocation failed; segment retained"); }
    }
    block *b=&p->blocks[best];uint64_t remaining=b->bytes-rounded;
    if(small?remaining>=512:remaining>MIB) {
        uint32_t next=vacant(p);if(!next)return fail(e,LIE_RESOURCE_LIMIT,"Cache pool split metadata exhausted");
        p->blocks[next]=(block){b->offset+rounded,remaining,0,b->segment,best,b->next};
        if(b->next)p->blocks[b->next].previous=next;
        b->next=next;b->bytes=rounded;++p->status.blocks;
    }
    b->requested=bytes;p->status.allocated_bytes+=b->bytes;p->status.requested_bytes+=bytes;*out=address(p,b);return LIE_OK;
}
lie_status lie_cache_pool_retire(lie_cache_pool *p,lie_cache_buffer v,lie_error *e) {
    lie_status r=check(p,1,e);if(r!=LIE_OK)return r;
    uint32_t found=0;
    for(uint32_t i=1;i<=p->options.max_blocks;++i)if(p->blocks[i].requested && address(p,&p->blocks[i])==v.data) { found=i;break; }
    if(!found || p->blocks[found].requested!=v.bytes)return fail(e,LIE_INVALID,"Invalid cache pool allocation loan");
    block *b=&p->blocks[found];p->status.allocated_bytes-=b->bytes;p->status.requested_bytes-=b->requested;b->requested=0;
    if(b->previous && !p->blocks[b->previous].requested) {
        uint32_t old=b->previous;block *previous=&p->blocks[old];b->offset=previous->offset;b->bytes+=previous->bytes;b->previous=previous->previous;
        if(b->previous)p->blocks[b->previous].next=found;
        *previous=(block){0};--p->status.blocks;
    }
    if(b->next && !p->blocks[b->next].requested) {
        uint32_t old=b->next;block *next=&p->blocks[old];b->bytes+=next->bytes;b->next=next->next;
        if(b->next)p->blocks[b->next].previous=found;
        *next=(block){0};--p->status.blocks;
    }
    return LIE_OK;
}
lie_status lie_cache_pool_empty(lie_cache_pool *p,lie_error *e) {
    lie_status r=check(p,1,e);if(r!=LIE_OK)return r;
    for(uint32_t small=0;small<2;++small)for(;;) {
        uint32_t best=0;
        for(uint32_t i=1;i<=p->options.max_blocks;++i) {
            block *b=&p->blocks[i];if(b->bytes && !b->requested && !b->previous && !b->next && p->segments[b->segment].small==small && earlier(p,i,best))best=i;
        }
        if(!best)break;
        block *b=&p->blocks[best];segment *s=&p->segments[b->segment];
        r=p->ops.release(p->context,(lie_cache_buffer){s->data,s->bytes},e);if(r!=LIE_OK) { p->status.failed=1;return r; }
        p->status.reserved_bytes-=s->bytes;--p->status.segments;--p->status.blocks;*s=(segment){0};*b=(block){0};
    }
    return LIE_OK;
}
lie_status lie_cache_pool_snapshot(lie_cache_pool *p,lie_cache_pool_status *out,lie_error *e) {
    lie_status r=check(p,1,e);if(r!=LIE_OK)return r;if(!out)return fail(e,LIE_INVALID,"Missing cache pool status");*out=p->status;return LIE_OK;
}
lie_status lie_cache_pool_close(lie_cache_pool **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing cache pool handle");
    lie_cache_pool *p=*out;if(!p)return LIE_OK;lie_status r=check(p,1,e);if(r!=LIE_OK)return r;
    if(p->status.allocated_bytes)return fail(e,LIE_INVALID,"Cache pool still has allocation loans");
    r=p->ops.drain(p->context,e);if(r!=LIE_OK) { p->status.failed=1;return r; }
    r=lie_cache_pool_empty(p,e);if(r!=LIE_OK)return r;
    free(p->blocks);free(p->segments);free(p);*out=NULL;return LIE_OK;
}
