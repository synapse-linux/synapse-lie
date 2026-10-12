/* SPDX-License-Identifier: MIT */
/* Original grammar mask operation/frontier order, shared C17 reactive owner. */
#include "lie/cuda_grammar_mask.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
enum {SHIFTS,BITS,EXPANDED,ANDED,BOOLS,PADDED,INVERTED,ROW_IDS,GATHERED,CLONED,ROLES};
struct lie_cuda_grammar_mask {
    pthread_t owner;int device;
    lie_cuda_memory *memory;lie_cuda_completion *completion;void *stream;
    uint32_t pinned,max_grid_y,valid_width,padded;
    lie_cuda_span arena,host,logits,guard;
    uint64_t offsets[ROLES],bytes[ROLES],host_indices,host_guard;
    lie_cuda_grammar_mask_options options;lie_cuda_grammar_mask_sizes sizes;
    lie_cuda_grammar_mask_status state;lie_cuda_completion_ticket ticket;
    lie_cuda_grammar_point_args shifts,allowed[5],invert,clone,masked;
    lie_cuda_grammar_index_args gather,put;
    uint32_t allowed_count;
};
static lie_status fail(lie_error *e,lie_status r,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return r;}
static lie_status result(cudaError_t r,lie_error *e) {return r==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(r));}
static uint64_t align(uint64_t n,uint64_t a) {return (n+a-1)&~(a-1);}
static int overlap(const void *a,uint64_t n,const void *b,uint64_t m) {uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return n && m && (x<=y?y-x<n:x-y<m);}
static int loan(const void *p,uint64_t n,uint32_t a) {uintptr_t at=(uintptr_t)p;return p && !(at%a) && n<=SIZE_MAX && n<=UINTPTR_MAX-at;}
static int external(lie_cuda_grammar_mask *p,const void *v,uint64_t n,uint32_t a) {
    return loan(v,n,a) && !overlap(v,n,p,sizeof(*p)) && !overlap(v,n,p->arena.data,p->arena.bytes) && !overlap(v,n,p->host.data,p->host.bytes);
}
static lie_status owner(lie_cuda_grammar_mask *p,uint32_t failed,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing original grammar mask owner");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Original grammar mask belongs to another owner thread");
    if(p->device>=0){int device;TRY(result(cudaGetDevice(&device),e));if(device!=p->device)return fail(e,LIE_WRONG_OWNER,"Original grammar mask belongs to another CUDA device");}
    if(p->state.phase==LIE_GMASK_FAILED && !failed)return fail(e,LIE_BACKEND_FAILED,"Original grammar mask owner is failed");
    return LIE_OK;
}
static lie_cuda_span lane(lie_cuda_grammar_mask *p,uint32_t role,uint64_t n) {
    return n && p->arena.data && n<=p->bytes[role]?(lie_cuda_span){(char *)p->arena.data+p->offsets[role],n}:(lie_cuda_span){0};
}
static lie_cuda_span host(lie_cuda_grammar_mask *p,uint64_t at,uint64_t n) {
    return n && p->host.data && at<=p->host.bytes && n<=p->host.bytes-at?(lie_cuda_span){(char *)p->host.data+at,n}:(lie_cuda_span){0};
}
static void geometry(const lie_cuda_grammar_mask_options *o,uint64_t *bytes) {
    uint64_t n=o->maximum_rows,words=((uint64_t)o->vocabulary+31)/32;
    bytes[SHIFTS]=8;bytes[BITS]=n*words*4;bytes[EXPANDED]=bytes[ANDED]=n*words*32;
    bytes[BOOLS]=bytes[PADDED]=bytes[INVERTED]=n*o->maximum_columns;bytes[ROW_IDS]=n*8;
    bytes[GATHERED]=bytes[CLONED]=n*o->maximum_columns*2;
}
lie_status lie_cuda_grammar_mask_plan(const lie_cuda_grammar_mask_options *o,lie_cuda_grammar_mask_sizes *out,lie_error *e) {
    if(!loan(o,sizeof(*o),_Alignof(lie_cuda_grammar_mask_options)) || !loan(out,sizeof(*out),_Alignof(lie_cuda_grammar_mask_sizes)) ||
       overlap(o,sizeof(*o),out,sizeof(*out)) || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) || !o->vocabulary || o->vocabulary>INT32_MAX-31 || !o->maximum_rows ||
       o->maximum_rows>65535 || !o->maximum_columns || o->metadata_budget_bytes<sizeof(lie_cuda_grammar_mask))return fail(e,LIE_INVALID,"Invalid original grammar mask admission");
    uint64_t bytes[ROLES],total=0;geometry(o,bytes);
    for(uint32_t i=0;i<ROLES;++i){if(bytes[i]>INT32_MAX || total>UINT64_MAX-align(bytes[i],256))return fail(e,LIE_RESOURCE_LIMIT,"Original grammar mask requires unsupported iterator extents");total+=align(bytes[i],256);}
    uint64_t pinned=align(bytes[BITS],64)+align(bytes[ROW_IDS],64)+4;
    if(total>SIZE_MAX || pinned>SIZE_MAX || total>o->device_budget_bytes || pinned>o->pinned_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Original grammar mask budget exceeded");
    *out=(lie_cuda_grammar_mask_sizes){total,pinned,sizeof(lie_cuda_grammar_mask),o->vocabulary,(o->vocabulary+31)/32,o->maximum_rows,o->maximum_columns};return LIE_OK;
}
lie_status lie_cuda_grammar_mask_create(lie_cuda_memory *memory,lie_cuda_completion *completion,const lie_cuda_grammar_mask_options *o,lie_cuda_grammar_mask **out,lie_error *e) {
    if(!memory || !completion || !loan(out,sizeof(*out),_Alignof(lie_cuda_grammar_mask *)) || *out ||
       overlap(out,sizeof(*out),o,sizeof(*o)))return fail(e,LIE_INVALID,"Invalid original grammar mask creation handle");
    lie_cuda_grammar_mask_sizes z;TRY(lie_cuda_grammar_mask_plan(o,&z,e));uint16_t endian=1;
    if(*(const uint8_t *)&endian!=1)return fail(e,LIE_UNSUPPORTED,"Original CUDA grammar byte view requires little endian metadata");
    lie_cuda_grammar_mask *p=calloc(1,sizeof(*p));if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Original grammar mask metadata allocation failed");
    p->owner=pthread_self();p->device=-1;p->memory=memory;p->completion=completion;p->options=*o;p->sizes=z;p->state.phase=LIE_GMASK_FAILED;*out=p;
    TRY(result(cudaGetDevice(&p->device),e));TRY(lie_cuda_memory_pin(memory,&p->stream,e));p->pinned=1;
    void *queue;TRY(lie_cuda_completion_stream(completion,&queue,e));if(queue!=p->stream)return fail(e,LIE_INVALID,"Original grammar mask completion differs from allocator queue");
    int y;TRY(result(cudaDeviceGetAttribute(&y,cudaDevAttrMaxGridDimY,p->device),e));if(y<=0)return fail(e,LIE_INVALID,"Invalid original grammar gather grid limit");p->max_grid_y=(uint32_t)y;
    geometry(o,p->bytes);uint64_t at=0;for(uint32_t i=0;i<ROLES;++i){p->offsets[i]=at;at+=align(p->bytes[i],256);}
    p->host_indices=align(p->bytes[BITS],64);p->host_guard=p->host_indices+align(p->bytes[ROW_IDS],64);
    p->arena.bytes=z.device_bytes;TRY(lie_cuda_memory_allocate(memory,p->arena.bytes,&p->arena.data,e));
    p->host.bytes=z.pinned_bytes;TRY(result(cudaHostAlloc(&p->host.data,(size_t)p->host.bytes,cudaHostAllocDefault),e));
    p->state.phase=LIE_GMASK_IDLE;return LIE_OK;
}
static lie_cuda_grammar_point_args point(lie_cuda_grammar_mask *p,uint32_t op,uint32_t n,uint32_t columns,lie_cuda_span output,lie_cuda_span input,lie_cuda_span other) {
    return (lie_cuda_grammar_point_args){.abi_version=1,.struct_bytes=sizeof(lie_cuda_grammar_point_args),.op=op,.rows=n,.columns=columns,
        .stream=p->stream,.inputs={input,other},.output=output,.guard=p->guard};
}
static lie_status validate_ops(lie_cuda_grammar_mask *p,uint32_t n,uint32_t k,uint32_t width,uint32_t offset,lie_error *e) {
    uint32_t full=p->sizes.words*32;uint64_t packed=(uint64_t)k*p->sizes.words*4,unpacked=packed*8,boolbytes=(uint64_t)k*width,values=boolbytes*2;
    p->shifts=point(p,LIE_GPOINT_ARANGE_U8,1,8,lane(p,SHIFTS,8),(lie_cuda_span){0},(lie_cuda_span){0});
    p->allowed_count=0;p->allowed[p->allowed_count++]=point(p,LIE_GPOINT_SHIFT_U8,(uint32_t)packed,8,lane(p,EXPANDED,unpacked),lane(p,BITS,packed),lane(p,SHIFTS,8));
    p->allowed[p->allowed_count++]=point(p,LIE_GPOINT_AND_U8,k,full,lane(p,ANDED,unpacked),lane(p,EXPANDED,unpacked),(lie_cuda_span){0});
    p->valid_width=offset<full?full-offset:0;if(p->valid_width>width)p->valid_width=width;p->padded=p->valid_width<width;
    uint64_t valid=(uint64_t)k*p->valid_width;
    if(p->valid_width){lie_cuda_span source=lane(p,ANDED,unpacked);source.data=(char *)source.data+offset;source.bytes-=offset;
        lie_cuda_grammar_point_args cast=point(p,LIE_GPOINT_CAST_BOOL,k,p->valid_width,lane(p,BOOLS,valid),source,(lie_cuda_span){0});
        cast.input_row_stride=full;p->allowed[p->allowed_count++]=cast;}
    if(p->padded){p->allowed[p->allowed_count++]=point(p,LIE_GPOINT_FILL_BOOL,k,width,lane(p,PADDED,boolbytes),(lie_cuda_span){0},(lie_cuda_span){0});
        if(p->valid_width){lie_cuda_grammar_point_args copy=point(p,LIE_GPOINT_COPY_BOOL,k,p->valid_width,lane(p,PADDED,boolbytes),lane(p,BOOLS,valid),(lie_cuda_span){0});
            copy.output_row_stride=width;p->allowed[p->allowed_count++]=copy;}}
    p->invert=point(p,LIE_GPOINT_NOT_BOOL,k,width,lane(p,INVERTED,boolbytes),lane(p,p->padded?PADDED:BOOLS,boolbytes),(lie_cuda_span){0});
    p->state.partial=k!=n;lie_cuda_span self=p->state.partial?lane(p,CLONED,values):p->logits;
    p->masked=point(p,LIE_GPOINT_MASK_BF16,k,width,self,self,lane(p,INVERTED,boolbytes));
    p->clone=point(p,LIE_GPOINT_COPY_BF16,k,width,lane(p,CLONED,values),lane(p,GATHERED,values),(lie_cuda_span){0});
    p->gather=(lie_cuda_grammar_index_args){1,sizeof(p->gather),0,n,k,width,p->max_grid_y,p->stream,p->logits,lane(p,ROW_IDS,(uint64_t)k*8),lane(p,GATHERED,values),p->guard};
    p->put=(lie_cuda_grammar_index_args){1,sizeof(p->put),1,n,k,width,p->max_grid_y,p->stream,lane(p,CLONED,values),lane(p,ROW_IDS,(uint64_t)k*8),p->logits,p->guard};
    lie_cuda_grammar_point_sizes z;TRY(lie_cuda_grammar_point_validate(&p->shifts,&z,e));
    for(uint32_t i=0;i<p->allowed_count;++i)TRY(lie_cuda_grammar_point_validate(p->allowed+i,&z,e));
    TRY(lie_cuda_grammar_point_validate(&p->invert,&z,e));TRY(lie_cuda_grammar_point_validate(&p->masked,&z,e));
    if(p->state.partial){TRY(lie_cuda_grammar_point_validate(&p->clone,&z,e));lie_cuda_grammar_index_sizes index;
        TRY(lie_cuda_grammar_index_validate(&p->gather,&index,e));TRY(lie_cuda_grammar_index_validate(&p->put,&index,e));}
    return LIE_OK;
}
static lie_status enqueue(lie_cuda_grammar_mask *p,const lie_cuda_grammar_point_args *a,lie_error *e) {
    lie_cuda_grammar_point_sizes z;TRY(lie_cuda_grammar_point_validate(a,&z,e));TRY(lie_cuda_grammar_point_enqueue(a,e));
    if(z.kind==LIE_GPOINT_MEMCPY)++p->state.device_copy_submissions;else ++p->state.kernel_submissions;return LIE_OK;
}
static lie_status transfer_frontier(lie_cuda_grammar_mask *p,lie_cuda_grammar_mask_phase phase,lie_error *e) {
    TRY(result(cudaMemcpyAsync(host(p,p->host_guard,4).data,p->guard.data,4,cudaMemcpyDeviceToHost,p->stream),e));
    TRY(lie_cuda_completion_arm(p->completion,&p->ticket,e));p->state.phase=phase;return LIE_OK;
}
static lie_status submit_tail(lie_cuda_grammar_mask *p,lie_error *e) {
    if(p->state.partial){TRY(lie_cuda_grammar_index_enqueue(&p->gather,e));++p->state.kernel_submissions;}
    TRY(enqueue(p,&p->invert,e));
    if(p->state.partial)TRY(enqueue(p,&p->clone,e));
    TRY(enqueue(p,&p->masked,e));
    if(p->state.partial){TRY(lie_cuda_grammar_index_enqueue(&p->put,e));++p->state.kernel_submissions;}
    lie_cuda_completion_state bridge;TRY(lie_cuda_completion_snapshot(p->completion,&bridge,e));
    if(bridge.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original grammar tail cannot hand off an active completion");
    p->state.handoff_generation=bridge.generation;p->state.phase=LIE_GMASK_SUBMITTED;return LIE_OK;
}
lie_status lie_cuda_grammar_mask_begin(lie_cuda_grammar_mask *p,lie_cuda_span logits,uint32_t width,uint32_t offset,const lie_grammar_constraint_window *w,lie_cuda_span guard,lie_error *e) {
    TRY(owner(p,0,e));if(p->state.phase!=LIE_GMASK_IDLE || !external(p,w,sizeof(*w),_Alignof(lie_grammar_constraint_window)) || !w->rows || w->rows>p->sizes.maximum_rows ||
       !width || width>p->sizes.maximum_columns || w->words!=p->sizes.words || w->constrained_rows>w->rows)return fail(e,LIE_INVALID,"Invalid original grammar mask window");
    uint64_t bytes=(uint64_t)w->rows*width*2,k=w->constrained_rows,packed=k*p->sizes.words*4;
    if(!external(p,logits.data,bytes,2) || bytes>logits.bytes || !external(p,guard.data,4,4) || guard.bytes<4 || overlap(logits.data,bytes,guard.data,4) ||
       (k && (!external(p,w->indices,k*4,4) || !external(p,w->bits,packed,4) || overlap(w->bits,packed,w->indices,k*4))) ||
       p->state.calls==UINT64_MAX || p->state.skipped==UINT64_MAX || p->state.completed_masks==UINT64_MAX || p->state.host_frontiers>UINT64_MAX-2 ||
       p->state.kernel_submissions>UINT64_MAX-12 || p->state.device_copy_submissions>UINT64_MAX-2)return fail(e,LIE_INVALID,"Invalid original grammar mask loans/counters");
    for(uint32_t i=0;i<k;++i)if(w->indices[i]>=w->rows || (i && w->indices[i]<=w->indices[i-1]))return fail(e,LIE_INVALID,"Original grammar rows must be unique ascending indices");
    lie_cuda_completion_state bridge;TRY(lie_cuda_completion_snapshot(p->completion,&bridge,e));if(bridge.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original grammar mask requires idle shared completion");
    /* Planning writes private descriptors only. Restore externally visible
     * state/borrows on structural refusal; no DMA/model logits mutation. */
    lie_cuda_grammar_mask_status previous=p->state;p->logits=(lie_cuda_span){logits.data,bytes};p->guard=(lie_cuda_span){guard.data,4};
    if(k){lie_status r=validate_ops(p,w->rows,(uint32_t)k,width,offset,e);if(r!=LIE_OK){p->state=previous;p->logits=p->guard=(lie_cuda_span){0};return r;}}
    p->state.rows=w->rows;p->state.constrained_rows=(uint32_t)k;p->state.columns=width;++p->state.calls;
    if(!k){++p->state.skipped;p->state.partial=0;p->state.phase=LIE_GMASK_SUBMITTED;return LIE_OK;}
    memcpy(host(p,0,packed).data,w->bits,(size_t)packed);int64_t *ids=host(p,p->host_indices,k*8).data;
    for(uint32_t i=0;i<k;++i)ids[i]=w->indices[i];
    p->state.phase=LIE_GMASK_FAILED;p->state.needs_drain=1;
    if(!p->state.shifts_cached){TRY(enqueue(p,&p->shifts,e));p->state.shifts_cached=1;}
    TRY(result(cudaMemcpyAsync(lane(p,BITS,packed).data,host(p,0,packed).data,(size_t)packed,cudaMemcpyHostToDevice,p->stream),e));
    return transfer_frontier(p,LIE_GMASK_BITS,e);
}
lie_status lie_cuda_grammar_mask_observe(lie_cuda_grammar_mask *p,uint32_t *submitted,lie_error *e) {
    TRY(owner(p,0,e));if(!external(p,submitted,4,4))return fail(e,LIE_INVALID,"Invalid original grammar mask submitted destination");
    *submitted=0;if(p->state.phase==LIE_GMASK_SUBMITTED){*submitted=1;return LIE_OK;}
    if(p->state.phase!=LIE_GMASK_BITS && p->state.phase!=LIE_GMASK_ROWS)return fail(e,LIE_INVALID,"Original grammar mask has no active transfer frontier");
    uint32_t done;lie_status r=lie_cuda_completion_observe(p->completion,p->ticket,&done,e);
    if(r!=LIE_OK){p->state.phase=LIE_GMASK_FAILED;return r;}if(!done)return LIE_OK;
    r=lie_cuda_completion_retire(p->completion,p->ticket,e);if(r!=LIE_OK){p->state.phase=LIE_GMASK_FAILED;return r;}
    p->ticket=(lie_cuda_completion_ticket){0};++p->state.host_frontiers;
    if(*(const uint32_t *)host(p,p->host_guard,4).data){p->state.phase=LIE_GMASK_FAILED;return fail(e,LIE_BACKEND_FAILED,"Original grammar mask transfer GPU guard failed");}
    uint32_t bits=p->state.phase==LIE_GMASK_BITS;p->state.phase=LIE_GMASK_FAILED;
    if(bits){for(uint32_t i=0;i<p->allowed_count;++i){r=enqueue(p,p->allowed+i,e);if(r!=LIE_OK)return r;}
        if(p->state.partial){uint64_t n=(uint64_t)p->state.constrained_rows*8;
            TRY(result(cudaMemcpyAsync(lane(p,ROW_IDS,n).data,host(p,p->host_indices,n).data,(size_t)n,cudaMemcpyHostToDevice,p->stream),e));
            return transfer_frontier(p,LIE_GMASK_ROWS,e);}}
    r=submit_tail(p,e);if(r!=LIE_OK)return r;*submitted=1;return LIE_OK;
}
lie_status lie_cuda_grammar_mask_take(lie_cuda_grammar_mask *p,lie_error *e) {
    TRY(owner(p,0,e));if(p->state.phase!=LIE_GMASK_SUBMITTED || p->ticket.owner)return fail(e,LIE_INVALID,"Original grammar mask is not submitted");
    if(p->state.needs_drain){lie_cuda_completion_state bridge;TRY(lie_cuda_completion_snapshot(p->completion,&bridge,e));
        if(bridge.phase!=LIE_CUDA_COMPLETION_IDLE || bridge.generation<=p->state.handoff_generation)
            return fail(e,LIE_INVALID,"Original grammar mask requires a newer checked parent completion");
        ++p->state.completed_masks;
    }
    p->state.needs_drain=0;p->state.phase=LIE_GMASK_IDLE;p->logits=p->guard=(lie_cuda_span){0};return LIE_OK;
}
lie_status lie_cuda_grammar_mask_snapshot(lie_cuda_grammar_mask *p,lie_cuda_grammar_mask_status *out,lie_error *e) {
    TRY(owner(p,1,e));if(!external(p,out,sizeof(*out),_Alignof(lie_cuda_grammar_mask_status)))return fail(e,LIE_INVALID,"Invalid original grammar mask status destination");
    lie_cuda_grammar_mask_status state=p->state;state.device_bytes_allocated=p->arena.data?p->arena.bytes:0;state.pinned_bytes_allocated=p->host.data?p->host.bytes:0;
    state.allocator_pinned=p->pinned;*out=state;return LIE_OK;
}
lie_status lie_cuda_grammar_mask_sizes_get(lie_cuda_grammar_mask *p,lie_cuda_grammar_mask_sizes *out,lie_error *e) {
    TRY(owner(p,1,e));if(!external(p,out,sizeof(*out),_Alignof(lie_cuda_grammar_mask_sizes)))return fail(e,LIE_INVALID,"Invalid original grammar mask size destination");*out=p->sizes;return LIE_OK;
}
lie_status lie_cuda_grammar_mask_hold(lie_cuda_grammar_mask *p,lie_error *e) {TRY(owner(p,0,e));if(p->state.holds==UINT32_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original grammar mask hold overflow");++p->state.holds;return LIE_OK;}
lie_status lie_cuda_grammar_mask_release(lie_cuda_grammar_mask *p,lie_error *e) {TRY(owner(p,1,e));if(!p->state.holds)return fail(e,LIE_INVALID,"Original grammar mask has no retained hold");--p->state.holds;return LIE_OK;}
lie_status lie_cuda_grammar_mask_abort(lie_cuda_grammar_mask *p,lie_error *e) {
    TRY(owner(p,1,e));if(p->state.needs_drain){TRY(result(cudaStreamSynchronize(p->stream),e));
        if(p->ticket.owner){lie_cuda_completion_state bridge;TRY(lie_cuda_completion_snapshot(p->completion,&bridge,e));
            if(bridge.phase!=LIE_CUDA_COMPLETION_FAILED){uint32_t done;TRY(lie_cuda_completion_observe(p->completion,p->ticket,&done,e));
                if(!done)return fail(e,LIE_BACKEND_FAILED,"Drained original grammar mask is not ready");
                TRY(lie_cuda_completion_retire(p->completion,p->ticket,e));
                }}}
    p->state.needs_drain=0;p->ticket=(lie_cuda_completion_ticket){0};p->logits=p->guard=(lie_cuda_span){0};p->state.phase=LIE_GMASK_FAILED;return LIE_OK;
}
lie_status lie_cuda_grammar_mask_close(lie_cuda_grammar_mask **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing original grammar mask close handle");
    lie_cuda_grammar_mask *p=*out;
    if(!p)return LIE_OK;
    TRY(owner(p,1,e));
    if(!external(p,out,sizeof(*out),_Alignof(lie_cuda_grammar_mask *)) || p->state.holds || p->state.needs_drain || p->ticket.owner ||
       (p->state.phase!=LIE_GMASK_IDLE && p->state.phase!=LIE_GMASK_FAILED))return fail(e,LIE_INVALID,"Original grammar mask still retains active loans");
    if(p->arena.data){TRY(lie_cuda_memory_retire(p->memory,(lie_cache_buffer){p->arena.data,p->arena.bytes},e));p->arena=(lie_cuda_span){0};}
    if(p->host.data){TRY(result(cudaFreeHost(p->host.data),e));p->host=(lie_cuda_span){0};}
    if(p->pinned){TRY(lie_cuda_memory_unpin(p->memory,e));p->pinned=0;}free(p);*out=NULL;return LIE_OK;
}
