/* SPDX-License-Identifier: MIT */
#include "cuda_draft_packet_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return r;}
static lie_status result(cudaError_t r,lie_error *e) {return r==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(r));}
lie_status lie_cuda_draft_packet_check(lie_cuda_draft_packet *p,uint32_t failed,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing draft packet owner");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Draft packet belongs to another thread");
    int device;TRY(result(cudaGetDevice(&device),e));
    if(device!=p->device)return fail(e,LIE_WRONG_OWNER,"Draft packet belongs to another device");
    if(!failed && p->failed)return fail(e,LIE_BACKEND_FAILED,"Draft packet owner is poisoned");
    return LIE_OK;
}
static lie_status allocate(lie_cuda_draft_packet *p,uint64_t bytes,lie_cuda_span *out,lie_error *e) {
    if(!bytes)return LIE_OK;
    void *v=NULL;lie_status r=lie_cuda_memory_allocate(p->memory,bytes,&v,e);*out=(lie_cuda_span){v,v?bytes:0};return r;
}
static lie_status create(lie_cuda_memory *memory,const lie_cuda_draft_packet_options *o,lie_cuda_draft_packet **out,uint32_t serial,lie_error *e) {
    if(!memory || !o || !out || *out || o->abi_version!=1 || o->struct_bytes!=sizeof(*o))return fail(e,LIE_INVALID,"Invalid draft packet construction");
    size_t sampler_bytes;TRY(serial?lie_draft_initial_sampler_plan(&o->sampler,&sampler_bytes,e):lie_draft_sampler_plan(&o->sampler,&sampler_bytes,e));
    uint32_t slots=o->sampler.slots,k=1;
    for(uint32_t i=0;i<slots;++i) {const lie_draft_sampling *s=o->sampler.sampling+i;
        uint64_t width=s->present && s->options.temperature>0?(s->options.top_k?(uint64_t)s->options.top_k+8:serial?o->sampler.vocabulary:1):1;
        if(width>o->sampler.vocabulary)width=o->sampler.vocabulary;
        if(width>k)k=(uint32_t)width;
    }
    uint32_t rows=serial?1:slots;
    uint64_t metadata=sizeof(lie_cuda_draft_packet)+(uint64_t)rows*k*4+sampler_bytes;
    if(metadata>o->metadata_budget_bytes || metadata>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Draft packet metadata exceeds budget");
    int device;TRY(result(cudaGetDevice(&device),e));
    lie_cuda_draft_packet *p=calloc(1,sizeof(*p));if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate draft packet owner");
    *out=p;p->owner=pthread_self();p->device=device;p->memory=memory;p->failed=1;p->serial=serial;
    memcpy(p->sampling,o->sampler.sampling,(size_t)slots*sizeof(*p->sampling));
    p->sizes=(lie_cuda_draft_packet_sizes){.metadata_bytes=metadata,.max_rows=rows,.vocabulary=o->sampler.vocabulary,.maximum_k=k};
    TRY(lie_cuda_memory_pin(memory,&p->stream,e));p->pinned=1;
    int sm,threads,regs,blocks;
    TRY(result(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,device),e));
    TRY(result(cudaDeviceGetAttribute(&threads,cudaDevAttrMaxThreadsPerMultiProcessor,device),e));
    TRY(result(cudaDeviceGetAttribute(&regs,cudaDevAttrMaxRegistersPerMultiprocessor,device),e));
    TRY(result(cudaDeviceGetAttribute(&blocks,cudaDevAttrMaxBlocksPerMultiprocessor,device),e));
    if(sm<=0 || threads<=0 || regs<=0 || blocks<=0)return fail(e,LIE_BACKEND_FAILED,"Invalid draft packet device attributes");
    p->topk_device=(lie_cuda_topk_device){(uint32_t)sm,(uint32_t)regs,(uint32_t)blocks};
    p->reduce_device=(lie_cuda_row_reduce_device){(uint32_t)sm,(uint32_t)threads};
    uint64_t arena=0,scan=0,pinned=0;
    for(uint32_t n=1;n<=rows;++n) {
        lie_cuda_draft_packet_layout z;TRY(lie_cuda_draft_packet_plan(n,o->sampler.vocabulary,k,&p->topk_device,&p->reduce_device,&z,e));
        TRY(lie_cuda_topk_scan_prepare(&z.topk,p->stream,p->scan+n-1,e));
        uint64_t bytes=z.topk.multiblock?(p->scan[n-1].bytes?p->scan[n-1].bytes:1):0;
        if(z.arena_bytes>arena)arena=z.arena_bytes;
        if(bytes>scan)scan=bytes;
        if(z.readback_bytes>pinned)pinned=z.readback_bytes;
    }
    p->sizes.device_bytes=arena+scan;p->sizes.pinned_bytes=pinned;
    if(p->sizes.device_bytes>o->device_budget_bytes || pinned>o->pinned_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Draft packet loans exceed budgets");
    TRY(serial?lie_draft_initial_sampler_create(&o->sampler,&p->sampler,e):lie_draft_sampler_create(&o->sampler,&p->sampler,e));
    p->columns=calloc((size_t)rows*k,sizeof(int32_t));if(!p->columns)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate draft packet column metadata");
    TRY(allocate(p,arena,&p->arena,e));TRY(allocate(p,scan,&p->scan_scratch,e));
    void *host=NULL;cudaError_t status=cudaMallocHost(&host,(size_t)pinned);p->host=(lie_cuda_span){host,host?pinned:0};TRY(result(status,e));
    p->failed=0;return LIE_OK;
}
lie_status lie_cuda_draft_packet_create(lie_cuda_memory *memory,const lie_cuda_draft_packet_options *o,lie_cuda_draft_packet **out,lie_error *e) {return create(memory,o,out,0,e);}
lie_status lie_cuda_draft_initial_packet_create(lie_cuda_memory *memory,const lie_cuda_draft_packet_options *o,lie_cuda_draft_packet **out,lie_error *e) {return create(memory,o,out,1,e);}
lie_status lie_cuda_draft_packet_snapshot(lie_cuda_draft_packet *p,lie_cuda_draft_packet_sizes *out,lie_error *e) {
    TRY(lie_cuda_draft_packet_check(p,0,e));if(!out)return fail(e,LIE_INVALID,"Missing draft packet size output");*out=p->sizes;return LIE_OK;
}
lie_status lie_cuda_draft_packet_close_retired(lie_cuda_draft_packet **out,lie_error *e) {
    if(!out)return LIE_INVALID;
    lie_cuda_draft_packet *p=*out;if(!p)return LIE_OK;
    TRY(lie_cuda_draft_packet_check(p,1,e));
    if(p->arena.data) {TRY(lie_cuda_memory_retire(p->memory,(lie_cache_buffer){p->arena.data,p->arena.bytes},e));p->arena=(lie_cuda_span){0};}
    if(p->scan_scratch.data) {TRY(lie_cuda_memory_retire(p->memory,(lie_cache_buffer){p->scan_scratch.data,p->scan_scratch.bytes},e));p->scan_scratch=(lie_cuda_span){0};}
    if(p->host.data) {TRY(result(cudaFreeHost(p->host.data),e));p->host=(lie_cuda_span){0};}
    if(p->pinned) {TRY(lie_cuda_memory_unpin(p->memory,e));p->pinned=0;}
    lie_draft_sampler_close(&p->sampler);free(p->columns);free(p);*out=NULL;return LIE_OK;
}
