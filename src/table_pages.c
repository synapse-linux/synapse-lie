/* SPDX-License-Identifier: MIT */
/* Buffered array-span prefetch/lock from frozen HostTable._prefetch/lock at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788. Copyright (c) 2026 TensorFold
 * contributors; retained MIT notice: third_party/TensorFold-LICENSE. */
#include "lie/table_pages.h"
#include <stdatomic.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
typedef struct {uint32_t range;size_t at,bytes;atomic_uint invoked;} page_job;
typedef struct {
    const lie_table_page_range *ranges;page_job *jobs;unsigned char *buffers;
    uint32_t count,readers;atomic_uint_fast64_t available;atomic_uint completed;
} read_batch;
static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return s;
}
static int valid_span(const void *p,size_t bytes,size_t alignment) {
    uintptr_t at=(uintptr_t)p;
    return at && !(at%alignment) && bytes<=UINTPTR_MAX-at;
}
static int overlap(const void *a,size_t n,const void *b,size_t m) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    return n && m && (x<=y?y-x<n:x-y<m);
}
lie_status lie_table_pages_shape_add(lie_table_page_sizes *out,size_t bytes,lie_error *e) {
    if(!valid_span(out,sizeof(*out),_Alignof(lie_table_page_sizes)) || !bytes ||
       out->readers || out->scratch_bytes || out->jobs>1048576)
        return fail(e,LIE_INVALID,"Invalid unfinished table page shape");
    uint64_t jobs=1+(bytes-1)/LIE_TABLE_PREFETCH_READ_BYTES;
    if(jobs>1048576-out->jobs || bytes>UINT64_MAX-out->source_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Mapped table page plan exceeds bounded jobs");
    out->jobs+=(uint32_t)jobs;out->source_bytes+=bytes;return LIE_OK;
}
lie_status lie_table_pages_shape_finish(lie_table_page_sizes *out,uint32_t readers,lie_error *e) {
    if(!valid_span(out,sizeof(*out),_Alignof(lie_table_page_sizes)) || !readers || readers>64 ||
       !out->jobs || out->jobs>1048576 || out->source_bytes<out->jobs || out->readers || out->scratch_bytes)
        return fail(e,LIE_INVALID,"Invalid table page shape completion");
    lie_table_page_sizes s=*out;s.readers=readers<s.jobs?readers:s.jobs;
    size_t jobs=(size_t)s.jobs*sizeof(page_job);
    if(jobs>SIZE_MAX-15)return fail(e,LIE_RESOURCE_LIMIT,"Page descriptor storage overflows");
    jobs=(jobs+15)&~(size_t)15;
    uint64_t buffers=(uint64_t)s.readers*LIE_TABLE_PREFETCH_READ_BYTES;
    if(buffers>SIZE_MAX-jobs)return fail(e,LIE_RESOURCE_LIMIT,"Page reader storage overflows");
    s.scratch_bytes=jobs+(size_t)buffers;*out=s;return LIE_OK;
}
lie_status lie_table_pages_plan(const lie_table_page_range *ranges,uint32_t count,uint32_t readers,lie_table_page_sizes *out,lie_error *e) {
    if(!count || count>65536 || !readers || readers>64 ||
       !valid_span(ranges,(size_t)count*sizeof(*ranges),_Alignof(lie_table_page_range)) ||
       !valid_span(out,sizeof(*out),_Alignof(lie_table_page_sizes)) ||
       overlap(ranges,(size_t)count*sizeof(*ranges),out,sizeof(*out)))
        return fail(e,LIE_INVALID,"Invalid mapped table page plan");
    lie_table_page_sizes s={0};
    for(uint32_t i=0;i<count;++i) {
        if(!ranges[i].bytes)return fail(e,LIE_INVALID,"Empty mapped table component");
        lie_status r=lie_weight_mapping_span_check(ranges[i].mapping,ranges[i].data,ranges[i].bytes,e);
        if(r!=LIE_OK)return r;
        if(overlap(ranges[i].data,ranges[i].bytes,out,sizeof(*out)))
            return fail(e,LIE_INVALID,"Page plan output overlaps immutable table data");
        r=lie_table_pages_shape_add(&s,ranges[i].bytes,e);if(r!=LIE_OK)return r;
    }
    lie_status r=lie_table_pages_shape_finish(&s,readers,e);if(r!=LIE_OK)return r;*out=s;return LIE_OK;
}
static lie_status read_piece(void *context,uint32_t i,lie_error *e) {
    read_batch *b=context;
    if(i>=b->count)return fail(e,LIE_INVALID,"Page dispatcher supplied an invalid job");
    page_job *j=b->jobs+i;
    if(atomic_exchange_explicit(&j->invoked,1,memory_order_relaxed))
        return fail(e,LIE_INVALID,"Page dispatcher repeated a job");
    uint_fast64_t mask=atomic_load_explicit(&b->available,memory_order_relaxed),next;
    uint32_t slot;
    do {
        if(!mask)return fail(e,LIE_RESOURCE_LIMIT,"Page dispatcher exceeded admitted readers");
        slot=0;while(!(mask&(UINT64_C(1)<<slot)))++slot;
        next=mask&~(UINT64_C(1)<<slot);
    } while(!atomic_compare_exchange_weak_explicit(&b->available,&mask,next,memory_order_acquire,memory_order_relaxed));
    const lie_table_page_range *range=b->ranges+j->range;
    lie_status r=lie_weight_mapping_read_span(range->mapping,(const unsigned char*)range->data+j->at,j->bytes,
                                            b->buffers+(size_t)slot*LIE_TABLE_PREFETCH_READ_BYTES,e);
    atomic_fetch_or_explicit(&b->available,UINT64_C(1)<<slot,memory_order_release);
    atomic_fetch_add_explicit(&b->completed,1,memory_order_relaxed);return r;
}
lie_status lie_table_pages_prefetch(const lie_table_page_range *ranges,uint32_t count,uint32_t readers,void *scratch,size_t bytes,const lie_io_batch *io,lie_error *e) {
    lie_table_page_sizes s;lie_status r=lie_table_pages_plan(ranges,count,readers,&s,e);if(r!=LIE_OK)return r;
    if(bytes<s.scratch_bytes)return fail(e,LIE_BUFFER_SMALL,"Whole-table page scratch is too small");
    if(!valid_span(scratch,s.scratch_bytes,_Alignof(max_align_t)) ||
       overlap(scratch,s.scratch_bytes,ranges,(size_t)count*sizeof(*ranges)) ||
       (io && (!valid_span(io,sizeof(*io),_Alignof(lie_io_batch)) || !io->run || overlap(scratch,s.scratch_bytes,io,sizeof(*io)))) ||
       (e && overlap(scratch,s.scratch_bytes,e,sizeof(*e))) || (!io && readers!=1))
        return fail(e,LIE_INVALID,"Invalid page scratch or dispatcher policy");
    for(uint32_t i=0;i<count;++i)if(overlap(scratch,s.scratch_bytes,ranges[i].data,ranges[i].bytes))
        return fail(e,LIE_INVALID,"Page scratch overlaps immutable table data");
    page_job *jobs=scratch;uint32_t index=0;
    for(uint32_t i=0;i<count;++i)for(size_t at=0;at<ranges[i].bytes;) {
        size_t n=ranges[i].bytes-at;if(n>LIE_TABLE_PREFETCH_READ_BYTES)n=LIE_TABLE_PREFETCH_READ_BYTES;
        jobs[index]=(page_job){.range=i,.at=at,.bytes=n};atomic_init(&jobs[index].invoked,0);++index;at+=n;
    }
    size_t descriptors=((size_t)s.jobs*sizeof(*jobs)+15)&~(size_t)15;
    read_batch batch={.ranges=ranges,.jobs=jobs,.buffers=(unsigned char*)scratch+descriptors,.count=s.jobs,.readers=s.readers};
    atomic_init(&batch.available,s.readers==64?UINT64_MAX:(UINT64_C(1)<<s.readers)-1);
    atomic_init(&batch.completed,0);
    if(io)r=io->run(io->context,s.jobs,read_piece,&batch,e);
    else for(uint32_t i=0;i<s.jobs;++i) {r=read_piece(&batch,i,e);if(r!=LIE_OK)break;}
    if(r==LIE_OK && atomic_load_explicit(&batch.completed,memory_order_relaxed)!=s.jobs)
        return fail(e,LIE_BACKEND_FAILED,"Page dispatcher did not complete every span");
    return r;
}
lie_status lie_table_pages_unlock(lie_table_page_locks *locks,lie_error *e) {
    if(!valid_span(locks,sizeof(*locks),_Alignof(lie_table_page_locks)))
        return fail(e,LIE_INVALID,"Missing or unaligned table page lock set");
    if(locks->count>65536 || locks->first>locks->count || locks->held>locks->count-locks->first ||
       (locks->count && !valid_span(locks->ranges,(size_t)locks->count*sizeof(*locks->ranges),_Alignof(lie_table_page_range))))
        return fail(e,LIE_INVALID,"Invalid retained page lock interval");
    locks->complete=0;
    while(locks->held) {
        const lie_table_page_range *range=locks->ranges+locks->first;
        lie_status r=lie_weight_mapping_unlock_span(range->mapping,range->data,range->bytes,e);
        if(r!=LIE_OK)return r;
        ++locks->first;--locks->held;
    }
    *locks=(lie_table_page_locks){0};return LIE_OK;
}
lie_status lie_table_pages_lock(const lie_table_page_range *ranges,uint32_t count,lie_table_page_locks *locks,uint32_t *locked,lie_error *e) {
    if(!valid_span(locks,sizeof(*locks),_Alignof(lie_table_page_locks)) ||
       !valid_span(locked,sizeof(*locked),_Alignof(uint32_t)) || locks->ranges ||
       locks->count || locks->held || locks->complete || locks->first || overlap(locks,sizeof(*locks),locked,sizeof(*locked)))
        return fail(e,LIE_INVALID,"Invalid new table page lock set");
    lie_table_page_sizes s;lie_status r=lie_table_pages_plan(ranges,count,1,&s,e);if(r!=LIE_OK)return r;
    if(overlap(ranges,(size_t)count*sizeof(*ranges),locks,sizeof(*locks)) ||
       overlap(ranges,(size_t)count*sizeof(*ranges),locked,sizeof(*locked)))
        return fail(e,LIE_INVALID,"Table page lock output overlaps borrowed ranges");
    for(uint32_t i=0;i<count;++i)if(overlap(ranges[i].data,ranges[i].bytes,locks,sizeof(*locks)) ||
                                  overlap(ranges[i].data,ranges[i].bytes,locked,sizeof(*locked)))
        return fail(e,LIE_INVALID,"Table page lock output overlaps immutable data");
    *locked=0;locks->ranges=ranges;locks->count=count;
    for(uint32_t i=0;i<count;++i) {
        uint32_t ok=0;r=lie_weight_mapping_lock_span(ranges[i].mapping,ranges[i].data,ranges[i].bytes,&ok,e);
        if(ok)++locks->held;
        if(r!=LIE_OK || !ok) {
            lie_error cleanup={0};lie_status retired=lie_table_pages_unlock(locks,&cleanup);
            if(retired!=LIE_OK) {if(e)*e=cleanup;return retired;}
            return r;
        }
    }
    locks->complete=1;*locked=1;return LIE_OK;
}
