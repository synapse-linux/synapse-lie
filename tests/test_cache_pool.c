/* SPDX-License-Identifier: MIT */
/* Native-profile allocator metadata/lifetime fixture. No numerical forward. */
#include "lie/cache_pool.h"
#include <assert.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#define MIB UINT64_C(1048576)
typedef struct {
    lie_cache_buffer live[16];uintptr_t next;
    unsigned allocs,releases,drains,oom,partial,release_failure,drain_failure;
    uint64_t released[16];
} backend;
static lie_status allocate(void *v,uint64_t n,void **out,lie_error *e) {
    (void)e;backend *b=v;++b->allocs;assert(!*out);
    if(b->oom) { --b->oom;return LIE_RESOURCE_LIMIT; }
    unsigned i;for(i=0;i<16 && b->live[i].data;++i){}assert(i<16);
    *out=(void*)b->next;b->live[i]=(lie_cache_buffer){*out,n};b->next+=(uintptr_t)n+16;
    return b->partial?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_status release(void *v,lie_cache_buffer p,lie_error *e) {
    (void)e;backend *b=v;if(b->release_failure) { --b->release_failure;return LIE_BACKEND_FAILED; }
    unsigned i;for(i=0;i<16 && b->live[i].data!=p.data;++i){}assert(i<16 && b->live[i].bytes==p.bytes);
    b->live[i]=(lie_cache_buffer){0};assert(b->releases<16);b->released[b->releases++]=p.bytes;return LIE_OK;
}
static lie_status drain(void *v,lie_error *e) {
    (void)e;backend *b=v;++b->drains;if(b->drain_failure) { --b->drain_failure;return LIE_BACKEND_FAILED; }return LIE_OK;
}
static lie_cache_pool *create(backend *b) {
    *b=(backend){.next=UINT64_C(0x100000000)};
    lie_cache_pool_options o={1,sizeof(o),32,16,128*MIB};lie_cache_pool_ops ops={1,sizeof(ops),allocate,release,drain};
    lie_cache_pool *p=NULL;assert(lie_cache_pool_create(&o,&ops,b,&p,NULL)==LIE_OK);return p;
}
static void *get(lie_cache_pool *p,uint64_t n) { void *v=NULL;assert(lie_cache_pool_allocate(p,n,&v,NULL)==LIE_OK);return v; }
static void put(lie_cache_pool *p,void *v,uint64_t n) { assert(lie_cache_pool_retire(p,(lie_cache_buffer){v,n},NULL)==LIE_OK); }
static lie_cache_pool_status snapshot(lie_cache_pool *p) { lie_cache_pool_status z;assert(lie_cache_pool_snapshot(p,&z,NULL)==LIE_OK);return z; }
static void close_pool(lie_cache_pool **p,backend *b) {
    assert(lie_cache_pool_close(p,NULL)==LIE_OK && !*p);
    for(unsigned i=0;i<16;++i)assert(!b->live[i].data);
}
static void *foreign(void *v) { assert(lie_cache_pool_empty(v,NULL)==LIE_WRONG_OWNER);return NULL; }
int main(void) {
    backend b;lie_cache_pool *p;
    const uint64_t requests[]={1,511,512,513,MIB,MIB+1,10*MIB-512,10*MIB,10*MIB+1};
    const uint64_t segments[]={2*MIB,2*MIB,2*MIB,2*MIB,2*MIB,20*MIB,20*MIB,10*MIB,12*MIB};
    for(unsigned i=0;i<sizeof(requests)/sizeof(*requests);++i) {
        p=create(&b);void *v=get(p,requests[i]);lie_cache_pool_status z=snapshot(p);
        assert(z.requested_bytes==requests[i] && z.reserved_bytes==segments[i] && z.segments==1 && !z.failed);
        uint64_t rounded=(requests[i]+511)&~UINT64_C(511),remaining=segments[i]-rounded;
        assert(z.allocated_bytes==((rounded<=MIB?remaining>=512:remaining>MIB)?rounded:segments[i]));
        put(p,v,requests[i]);z=snapshot(p);assert(!z.allocated_bytes && !z.requested_bytes && z.blocks==1);
        close_pool(&p,&b);
    }
    p=create(&b);void *a=get(p,2*MIB),*v=get(p,2*MIB),*c=get(p,3*MIB);
    put(p,v,2*MIB);void *reuse=get(p,3*MIB/2);assert(reuse==v && b.allocs==1 && !b.releases && !b.drains);
    assert(snapshot(p).allocated_bytes==7*MIB);put(p,reuse,3*MIB/2);
    put(p,a,2*MIB);put(p,c,3*MIB);assert(snapshot(p).blocks==1);
    reuse=get(p,2*MIB);assert(reuse==a && b.allocs==1);put(p,reuse,2*MIB);close_pool(&p,&b);
    p=create(&b);a=get(p,1);v=get(p,2*MIB);put(p,a,1);put(p,v,2*MIB);
    reuse=get(p,7);assert(reuse==a && b.allocs==2);assert(lie_cache_pool_empty(p,NULL)==LIE_OK);
    assert(b.releases==1 && b.released[0]==20*MIB && snapshot(p).reserved_bytes==2*MIB && !b.drains);
    put(p,reuse,7);close_pool(&p,&b);assert(b.released[1]==2*MIB);
    /* Default single-queue OOM release/retry: cached small segment cannot
     * satisfy a large request, so it is released before the retry. */
    p=create(&b);a=get(p,1);put(p,a,1);b.oom=1;v=get(p,2*MIB);
    assert(b.allocs==3 && b.releases==1 && b.released[0]==2*MIB && !snapshot(p).failed && !b.drains);
    put(p,v,2*MIB);close_pool(&p,&b);
    p=create(&b);b.oom=2;v=NULL;assert(lie_cache_pool_allocate(p,2*MIB,&v,NULL)==LIE_RESOURCE_LIMIT && !v && b.allocs==2 && !snapshot(p).failed);
    v=get(p,2*MIB);put(p,v,2*MIB);close_pool(&p,&b);
    p=create(&b);b.partial=1;v=NULL;assert(lie_cache_pool_allocate(p,1,&v,NULL)==LIE_BACKEND_FAILED && !v);
    assert(snapshot(p).failed && snapshot(p).reserved_bytes==2*MIB);close_pool(&p,&b);
    p=create(&b);v=get(p,513);assert(lie_cache_pool_retire(p,(lie_cache_buffer){v,512},NULL)==LIE_INVALID && snapshot(p).requested_bytes==513);
    assert(lie_cache_pool_close(&p,NULL)==LIE_INVALID && p);put(p,v,513);
    b.release_failure=1;assert(lie_cache_pool_empty(p,NULL)==LIE_BACKEND_FAILED && snapshot(p).reserved_bytes==2*MIB);
    b.drain_failure=1;assert(lie_cache_pool_close(&p,NULL)==LIE_BACKEND_FAILED && p);close_pool(&p,&b);
    p=create(&b);pthread_t t;assert(!pthread_create(&t,NULL,foreign,p) && !pthread_join(t,NULL));close_pool(&p,&b);
    puts("C17 native cache pool: rounding, best fit, split/coalescing, pool isolation, ordered empty, OOM retry and retained failures PASS (HOST METADATA ONLY)");return 0;
}
