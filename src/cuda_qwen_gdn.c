/* SPDX-License-Identifier: MIT */
/* Actual original shared GDN resource/factory owner; no CPU model forward. */
#include "cuda_qwen_gdn_internal.h"
#include "cuda_qwen_buffers_internal.h"
#include "cuda_gdn_cycle_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static lie_status result(lie_cuda_qwen_gdn *p,cudaError_t ce,lie_error *e) {
    if(ce==cudaSuccess)return LIE_OK;
    p->failed=1;return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(ce));
}
static lie_status check(lie_cuda_qwen_gdn *p,uint32_t failed,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing original shared GDN owner");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Shared GDN belongs to another thread");
    int device;lie_status r=result(p,cudaGetDevice(&device),e);if(r!=LIE_OK)return r;
    if(device!=p->device)return fail(e,LIE_WRONG_OWNER,"Shared GDN belongs to another device");
    if(!failed && (p->failed || p->closing ||
       (p->cycle && p->cycle->round.phase==LIE_GDN_CYCLE_FAILED) ||
       (p->secondary_cycle && p->secondary_cycle->round.phase==LIE_GDN_CYCLE_FAILED)))
        return fail(e,LIE_BACKEND_FAILED,"Shared GDN is poisoned or closing");
    return LIE_OK;
}
static int destination(lie_cuda_qwen_gdn *p,const void *data,uint64_t bytes,size_t align) {
    uintptr_t at=(uintptr_t)data,owner=(uintptr_t)p;
    if(!at || at%align || bytes>UINTPTR_MAX-at || (at<owner+sizeof(*p) && owner<at+bytes))return 0;
    for(unsigned i=0;i<LIE_GDN_PINNED_CACHE_SLOTS;++i) {
        uintptr_t q=(uintptr_t)p->pinned[i].data;uint64_t n=p->pinned[i].bytes;
        if(q && at<q+n && q<at+bytes)return 0;
    }
    for(unsigned i=0;i<LIE_GDN_CYCLE_FIELD_COUNT;++i) {
        lie_cuda_span a=p->fields.buffers[i];uintptr_t q=(uintptr_t)a.data;
        if(a.bytes && at<q+a.bytes && q<at+bytes)return 0;
    }
    if(p->core) {size_t n=0;lie_pending_rows_plan(&p->sizes.core,&n,NULL);uintptr_t q=(uintptr_t)p->core;if(at<q+n && q<at+bytes)return 0;}
    lie_cuda_gdn_cycle *cycles[]={p->cycle,p->secondary_cycle};
    for(unsigned ci=0;ci<2;++ci)if(cycles[ci]) {
        lie_cuda_gdn_cycle *cycle=cycles[ci];
        uintptr_t q=(uintptr_t)cycle;if(at<q+sizeof(*cycle) && q<at+bytes)return 0;
        q=(uintptr_t)cycle->round.host;if(q && at<q+p->sizes.fields.pinned_bytes && q<at+bytes)return 0;
        for(unsigned i=LIE_GDN_CYCLE_INTEGERS;i<LIE_GDN_CYCLE_FIELD_COUNT;++i) {
            lie_cuda_span s=cycle->round.fields.buffers[i];q=(uintptr_t)s.data;
            if(q && at<q+s.bytes && q<at+bytes)return 0;
        }
        size_t n=0;lie_cuda_gdn_pending_plan(&p->sizes.core,p->sizes.nk,p->sizes.nv,&n,NULL);
        q=(uintptr_t)cycle->round.binding;if(q && at<q+n && q<at+bytes)return 0;
    }
    if(p->group_held)for(unsigned role=0;role<LIE_QWB_GROUP_COUNT;++role)if(p->group->roles[role]) {
        lie_cuda_qwen_buffers *b=p->group->roles[role];uintptr_t q=(uintptr_t)b;
        if(at<q+sizeof(*b) && q<at+bytes)return 0;
        for(unsigned i=0;i<LIE_QWB_COUNT;++i) {
            q=(uintptr_t)b->tensors[i].data;uint64_t n=b->layout.tensors[i].allocation_bytes;
            if(n && at<q+n && q<at+bytes)return 0;
        }
    }
    return 1;
}
static lie_status acquire_y(void *ctx,uint64_t bytes,lie_cuda_span *out,lie_error *e) {
    lie_cuda_qwen_gdn *p=ctx;void *data=NULL;lie_status r=lie_cuda_memory_allocate(p->memory,bytes,&data,e);
    *out=(lie_cuda_span){data,data?bytes:0};return r;
}
static lie_status retire_y(void *ctx,lie_cuda_span y,lie_error *e) {
    lie_cuda_qwen_gdn *p=ctx;return lie_cuda_memory_retire(p->memory,(lie_cache_buffer){y.data,y.bytes},e);
}
/* Default pinned-cache policy from the recorded PyTorch host allocator:
 * PowerOf2Ceil(size), exact-size bin and LIFO free blocks. Completion is proven
 * by the cycle's existing shared event/drain before returning a HOST block.
 * Reference: third_party/pytorch-9186a08b2c-host-cache; upstream BSD notices. */
static lie_status acquire_table(void *ctx,lie_cuda_gdn_cycle_field field,uint64_t bytes,lie_cuda_span *host,lie_cuda_span *device,lie_error *e) {
    lie_cuda_qwen_gdn *p=ctx;uint64_t rounded=1;
    if(field<LIE_GDN_CYCLE_INTEGERS || field>=LIE_GDN_CYCLE_FIELD_COUNT || !bytes || bytes>p->sizes.fields.bytes[field])
        return fail(e,LIE_INVALID,"Invalid original GDN table request");
    while(rounded<bytes)rounded*=2u;
    lie_gdn_pinned_block *block=NULL;
    for(unsigned i=0;i<LIE_GDN_PINNED_CACHE_SLOTS;++i)if(p->pinned[i].data && !p->pinned[i].active && p->pinned[i].bytes==rounded &&
       (!block || p->pinned[i].retired>block->retired))block=p->pinned+i;
    if(!block) {
        for(unsigned i=0;i<LIE_GDN_PINNED_CACHE_SLOTS;++i)if(!p->pinned[i].data) {block=p->pinned+i;break;}
        uint64_t budget=p->sizes.pinned_bytes-2u*p->sizes.fields.pinned_bytes;
        if(!block || rounded>budget-p->pinned_cached_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Original GDN pinned cache exhausted");
        void *data=NULL;lie_status r=result(p,cudaMallocHost(&data,(size_t)rounded),e);
        if(data) {block->data=data;block->bytes=rounded;p->pinned_cached_bytes+=rounded;}
        if(r!=LIE_OK) {if(data) {block->active=1;block->logical=bytes;*host=(lie_cuda_span){data,bytes};}return r;}
    }
    block->active=1;block->logical=bytes;*host=(lie_cuda_span){block->data,bytes};
    void *data=NULL;lie_status r=lie_cuda_memory_allocate(p->memory,bytes,&data,e);
    *device=(lie_cuda_span){data,data?bytes:0};return r;
}
static lie_status retire_table_host(void *ctx,lie_cuda_gdn_cycle_field field,lie_cuda_span host,lie_error *e) {
    (void)field;lie_cuda_qwen_gdn *p=ctx;
    if(p->pinned_serial==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original GDN pinned retirement generation exhausted");
    for(unsigned i=0;i<LIE_GDN_PINNED_CACHE_SLOTS;++i)if(p->pinned[i].data==host.data && p->pinned[i].active && p->pinned[i].logical==host.bytes) {
        p->pinned[i].active=0;p->pinned[i].logical=0;p->pinned[i].retired=++p->pinned_serial;return LIE_OK;
    }
    return fail(e,LIE_INVALID,"Original GDN pinned table has no matching active loan");
}
static lie_status retire_table_device(void *ctx,lie_cuda_gdn_cycle_field field,lie_cuda_span device,lie_error *e) {
    (void)field;lie_cuda_qwen_gdn *p=ctx;return lie_cuda_memory_retire(p->memory,(lie_cache_buffer){device.data,device.bytes},e);
}
lie_status lie_cuda_qwen_gdn_create(const lie_qwen_mlx_config *c,const lie_cuda_qwen_gdn_options *o,lie_cuda_memory *memory,
                                    lie_cuda_qwen_buffers_group *group,lie_cuda_qwen_gdn **out,lie_error *e) {
    if(!memory || !group || !out || *out)return fail(e,LIE_INVALID,"Invalid original shared GDN destination");
    lie_cuda_qwen_gdn_sizes z;lie_status r=lie_cuda_qwen_gdn_plan(c,o,&z,e);if(r!=LIE_OK)return r;
    int device;if(cudaGetDevice(&device)!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,"Cannot determine shared GDN device");
    lie_cuda_qwen_gdn *p=calloc(1,sizeof(*p));if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate shared GDN metadata");
    p->owner=pthread_self();p->device=device;p->failed=1;p->memory=memory;p->group=group;p->sizes=z;*out=p;
    r=lie_cuda_qwen_buffers_group_hold(group,LIE_QWB_DECODE,&p->window,e);if(r!=LIE_OK)return r;p->group_held=1;
    if(group->roles[LIE_QWB_DECODE]->memory!=memory || p->window.layout->options.rows!=z.core.max_rows ||
       p->window.layout->linear_layers!=z.core.layers || p->window.layout->options.prefill ||
       p->window.layout->projection_width!=(2u*z.nk+2u*z.nv)*128u+2u*z.nv)
        return fail(e,LIE_INVALID,"Original shared GDN does not match its decode window or allocator");
    r=lie_cuda_memory_pin(memory,&p->stream,e);if(r!=LIE_OK)return r;p->memory_pinned=1;
    if(p->stream!=p->window.stream)return fail(e,LIE_INVALID,"Original shared GDN queues differ");
    p->fields.buffers[LIE_GDN_CYCLE_PROJECTION]=p->window.tensors[LIE_QWB_PROJ];
    p->fields.buffers[LIE_GDN_CYCLE_OUT]=p->window.tensors[LIE_QWB_GOUT];
    p->fields.buffers[LIE_GDN_CYCLE_XS]=p->window.tensors[LIE_QWB_GXS];
    r=lie_pending_rows_create(&z.core,&p->core,e);if(r!=LIE_OK)return r;
    for(unsigned i=0;i<5;++i) {
        void *data=NULL;r=lie_cuda_memory_allocate(memory,z.fields.bytes[i],&data,e);
        p->fields.buffers[i]=(lie_cuda_span){data,data?z.fields.bytes[i]:0};if(r!=LIE_OK)return r;
    }
    lie_cuda_gdn_y_factory factory={1,sizeof(factory),p,acquire_y,retire_y};
    lie_cuda_gdn_table_factory tables={1,sizeof(tables),p,acquire_table,retire_table_host,retire_table_device};
    r=lie_cuda_gdn_cycle_create_factories(p->core,z.nk,z.nv,&p->fields,&factory,&tables,p->stream,z.fields.metadata_bytes,z.fields.pinned_bytes,&p->cycle,e);
    if(r!=LIE_OK)return r;
    r=lie_cuda_gdn_cycle_create_factories(p->core,z.nk,z.nv,&p->fields,&factory,&tables,p->stream,z.fields.metadata_bytes,z.fields.pinned_bytes,&p->secondary_cycle,e);
    if(r==LIE_OK)p->failed=0;
    return r;
}
lie_status lie_cuda_qwen_gdn_hold(lie_cuda_qwen_gdn *p,lie_cuda_qwen_gdn_view *out,lie_error *e) {
    lie_status r=check(p,0,e);if(r!=LIE_OK)return r;
    if(!destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_gdn_view)))return fail(e,LIE_INVALID,"Invalid shared GDN loan output");
    if(p->holds==UINT32_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Shared GDN hold counter exhausted");
    *out=(lie_cuda_qwen_gdn_view){p->core,p->cycle,p->fields,p->stream};++p->holds;return LIE_OK;
}
lie_status lie_cuda_qwen_gdn_release(lie_cuda_qwen_gdn *p,lie_error *e) {
    lie_status r=check(p,1,e);if(r!=LIE_OK)return r;
    if(!p->holds)return fail(e,LIE_INVALID,"Shared GDN has no hold");
    --p->holds;return LIE_OK;
}
lie_status lie_cuda_qwen_gdn_snapshot(lie_cuda_qwen_gdn *p,lie_cuda_qwen_gdn_status *out,lie_error *e) {
    lie_status r=check(p,1,e);if(r!=LIE_OK)return r;
    if(!destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_gdn_status)))return fail(e,LIE_INVALID,"Invalid shared GDN status output");
    lie_cuda_qwen_gdn_status s={p->holds,p->failed ||
        (p->cycle && p->cycle->round.phase==LIE_GDN_CYCLE_FAILED) ||
        (p->secondary_cycle && p->secondary_cycle->round.phase==LIE_GDN_CYCLE_FAILED),p->closing,0};
    for(unsigned i=0;i<5;++i)if(p->fields.buffers[i].data)++s.owned_allocations;
    *out=s;return LIE_OK;
}
lie_status lie_cuda_qwen_gdn_close(lie_cuda_qwen_gdn **handle,lie_error *e) {
    if(!handle)return fail(e,LIE_INVALID,"Missing shared GDN handle");
    lie_cuda_qwen_gdn *p=*handle;if(!p)return LIE_OK;lie_status r=check(p,1,e);if(r!=LIE_OK)return r;
    if(!destination(p,handle,sizeof(*handle),_Alignof(lie_cuda_qwen_gdn *)) || p->holds)
        return fail(e,LIE_INVALID,"Shared GDN still has consumers or an overlapping handle");
    lie_cuda_gdn_cycle *cycles[]={p->cycle,p->secondary_cycle};
    for(unsigned ci=0;ci<2;++ci)if(cycles[ci] && cycles[ci]->round.phase!=LIE_GDN_CYCLE_IDLE &&
       cycles[ci]->round.phase!=LIE_GDN_CYCLE_FAILED)
        return fail(e,LIE_INVALID,"Shared GDN cycle still has an active frontier");
    if(p->core && (!p->cycle || p->cycle->round.phase==LIE_GDN_CYCLE_IDLE) &&
       (!p->secondary_cycle || p->secondary_cycle->round.phase==LIE_GDN_CYCLE_IDLE)) {
        lie_pending_rows_status state;r=lie_pending_rows_snapshot(p->core,&state,e);if(r!=LIE_OK)return r;
        if(state.phase!=LIE_PENDING_IDLE && state.phase!=LIE_PENDING_FAILED)
            return fail(e,LIE_INVALID,"Shared GDN core still has an active frontier");
    }
    p->closing=1;
    if(p->stream && !p->drained) {r=result(p,cudaStreamSynchronize(p->stream),e);if(r!=LIE_OK)return r;p->drained=1;}
    lie_cuda_gdn_cycle **first=&p->cycle,**second=&p->secondary_cycle;
    if(p->secondary_cycle && (!p->cycle ||
       p->secondary_cycle->round.ticket.generation>p->cycle->round.ticket.generation)) {
        first=&p->secondary_cycle;second=&p->cycle;
    }
    r=lie_cuda_gdn_cycle_close(first,e);if(r!=LIE_OK)return r;
    r=lie_cuda_gdn_cycle_close(second,e);if(r!=LIE_OK)return r;
    r=lie_pending_rows_close(&p->core,e);if(r!=LIE_OK)return r;p->closing=1;
    for(unsigned i=LIE_GDN_PINNED_CACHE_SLOTS;i--;)if(p->pinned[i].data) {
        if(p->pinned[i].active)return fail(e,LIE_INVALID,"Shared GDN still retains a pinned table loan");
        r=result(p,cudaFreeHost(p->pinned[i].data),e);if(r!=LIE_OK)return r;
        p->pinned_cached_bytes-=p->pinned[i].bytes;p->pinned[i]=(lie_gdn_pinned_block){0};
    }
    for(unsigned i=5;i--;)if(p->fields.buffers[i].data) {
        lie_cuda_span a=p->fields.buffers[i];r=lie_cuda_memory_retire(p->memory,(lie_cache_buffer){a.data,a.bytes},e);if(r!=LIE_OK)return r;
        p->fields.buffers[i]=(lie_cuda_span){0};
    }
    if(p->memory_pinned) {r=lie_cuda_memory_unpin(p->memory,e);if(r!=LIE_OK)return r;p->memory_pinned=0;}
    if(p->group_held) {r=lie_cuda_qwen_buffers_group_release(p->group,LIE_QWB_DECODE,e);if(r!=LIE_OK)return r;p->group_held=0;}
    free(p);*handle=NULL;return LIE_OK;
}
