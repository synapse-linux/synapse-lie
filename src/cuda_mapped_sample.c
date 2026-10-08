/* SPDX-License-Identifier: MIT */
/* TensorFold17c73e18 decode.sample_mapped, shared C17 owner. Numerical work
 * stays in the separately attributed original CUDA operators. */
#include "lie/cuda_mapped_sample.h"
#include "lie/cuda_reduce.h"
#include "lie/cuda_pointwise.h"
#include "lie/cuda_index.h"
#include "lie/choose_rows.h"
#include "cuda_topk_internal.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
enum {IDLE,VALUES,IDS,READY,FAILED};
enum {F32,VALS,COLS,MAPPED,REDUCE,TOPK,SCAN,ROLES};
struct lie_cuda_mapped_sample {
    pthread_t owner;int device;uint32_t phase,pinned,needs_drain,slot,k,greedy;
    lie_cuda_memory *memory;void *stream;lie_cuda_completion *completion;
    lie_cuda_completion_ticket ticket;
    lie_cuda_mapped_sample_options options;lie_cuda_mapped_sample_sizes sizes;
    lie_draft_sampling sampling[LIE_DRAFT_MAX_SLOTS];
    lie_cuda_topk_scan_plan scans[LIE_DRAFT_MAX_SLOTS];
    lie_cuda_topk_device topk_device;lie_cuda_row_reduce_device reduce_device;
    lie_cuda_span arena,host,logits,guard;
    uint64_t offsets[ROLES],bytes[ROLES],host_ids,host_guard,position;
    lie_choose_rows *choose;int32_t token;
    lie_cuda_reduce_args reduce;lie_cuda_pointwise_args cast,fill;
    lie_cuda_topk_args topk;lie_cuda_index_args index;
};
static lie_status fail(lie_error *e,lie_status r,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return r;}
static lie_status result(cudaError_t r,lie_error *e) {return r==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(r));}
static lie_status owner(lie_cuda_mapped_sample *p,uint32_t failed,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing mapped sampling owner");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Mapped sampling belongs to another thread");
    int d;TRY(result(cudaGetDevice(&d),e));if(d!=p->device)return fail(e,LIE_WRONG_OWNER,"Mapped sampling belongs to another device");
    if(!failed && p->phase==FAILED)return fail(e,LIE_BACKEND_FAILED,"Mapped sampling is poisoned");
    return LIE_OK;
}
static uint64_t aligned(uint64_t n) {return (n+255)&~UINT64_C(255);}
static void grow(uint64_t *n,uint64_t value) {if(*n<value)*n=value;}
static lie_cuda_span lane(lie_cuda_mapped_sample *p,uint32_t role,uint64_t n) {
    return n && n<=p->bytes[role] && p->arena.data?(lie_cuda_span){(char *)p->arena.data+p->offsets[role],n}:(lie_cuda_span){0};
}
static lie_cuda_span host(lie_cuda_mapped_sample *p,uint64_t offset,uint64_t n) {
    return n && p->host.data && offset<=p->host.bytes && n<=p->host.bytes-offset?(lie_cuda_span){(char *)p->host.data+offset,n}:(lie_cuda_span){0};
}
static int overlaps(const void *a,uint64_t n,const void *b,uint64_t m) {uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return n && m && (x<=y?y-x<n:x-y<m);}
static int external(lie_cuda_mapped_sample *p,const void *a,uint64_t n,uint32_t alignment) {
    uintptr_t at=(uintptr_t)a;
    return at && !(at%alignment) && n<=SIZE_MAX && n<=UINTPTR_MAX-at &&
        !overlaps(a,n,p,sizeof(*p)) && !overlaps(a,n,p->arena.data,p->arena.bytes) && !overlaps(a,n,p->host.data,p->host.bytes);
}
static uint32_t width(const lie_cuda_mapped_sample *p,uint32_t slot) {
    const lie_draft_sampling *s=p->sampling+slot;
    if(!s->present || s->options.temperature<=0)return 1;
    uint64_t k=s->options.top_k?(uint64_t)s->options.top_k+8:p->options.columns;
    return k>p->options.columns?p->options.columns:(uint32_t)k;
}
lie_status lie_cuda_mapped_sample_create(lie_cuda_memory *memory,lie_cuda_completion *completion,const lie_cuda_mapped_sample_options *o,lie_cuda_mapped_sample **out,lie_error *e) {
    if(!memory || !completion || !o || !out || *out || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) ||
       !o->columns || o->columns>INT32_MAX/8 || !o->physical_vocabulary || o->physical_vocabulary>INT32_MAX ||
       !o->slots || o->slots>LIE_DRAFT_MAX_SLOTS || !o->sampling || (uintptr_t)o->sampling%_Alignof(lie_draft_sampling) ||
       !o->map.data || (uintptr_t)o->map.data%8 || o->map.bytes<(uint64_t)o->columns*8 ||
       (uint64_t)o->columns*8>UINTPTR_MAX-(uintptr_t)o->map.data)return fail(e,LIE_INVALID,"Invalid original mapped sampling admission");
    for(uint32_t i=0;i<o->slots;++i) {const lie_draft_sampling *s=o->sampling+i;
        if(s->present>1 || (s->present && (!isfinite(s->options.temperature) || !isfinite(s->options.top_p) || s->options.top_p<0 || s->options.top_p>1 ||
           !isfinite(s->min_p) || s->min_p<0)))return fail(e,LIE_INVALID,"Invalid mapped sampling policy");
    }
    lie_cuda_completion_state state;TRY(lie_cuda_completion_snapshot(completion,&state,e));
    if(state.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Mapped sampling requires an idle completion");
    if(sizeof(lie_cuda_mapped_sample)>o->metadata_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Mapped sampling owner exceeds metadata budget");
    int device;TRY(result(cudaGetDevice(&device),e));
    lie_cuda_mapped_sample *p=calloc(1,sizeof(*p));if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate mapped sampling owner");
    *out=p;p->owner=pthread_self();p->device=device;p->phase=FAILED;p->memory=memory;p->completion=completion;p->options=*o;
    memcpy(p->sampling,o->sampling,(size_t)o->slots*sizeof(*p->sampling));p->options.sampling=p->sampling;
    TRY(lie_cuda_memory_pin(memory,&p->stream,e));p->pinned=1;void *queue;TRY(lie_cuda_completion_stream(completion,&queue,e));
    if(queue!=p->stream)return fail(e,LIE_INVALID,"Mapped sampling completion uses another queue");
    int sm,threads,regs,blocks;
    TRY(result(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,device),e));
    TRY(result(cudaDeviceGetAttribute(&threads,cudaDevAttrMaxThreadsPerMultiProcessor,device),e));
    TRY(result(cudaDeviceGetAttribute(&regs,cudaDevAttrMaxRegistersPerMultiprocessor,device),e));
    TRY(result(cudaDeviceGetAttribute(&blocks,cudaDevAttrMaxBlocksPerMultiprocessor,device),e));
    if(sm<=0 || threads<=0 || regs<=0 || blocks<=0)return fail(e,LIE_BACKEND_FAILED,"Invalid mapped sampling device attributes");
    p->topk_device=(lie_cuda_topk_device){(uint32_t)sm,(uint32_t)regs,(uint32_t)blocks};
    p->reduce_device=(lie_cuda_row_reduce_device){(uint32_t)sm,(uint32_t)threads};
    uint32_t maximum=1;
    for(uint32_t i=0;i<o->slots;++i) {
        uint32_t k=width(p,i);if(k>maximum)maximum=k;
        if(!p->sampling[i].present || p->sampling[i].options.temperature<=0) {
            lie_cuda_reduce_sizes z={0};if(o->columns>1)TRY(lie_cuda_reduce_plan(LIE_CUDA_REDUCE_ARGMAX_BF16,1,o->columns,&p->reduce_device,&z,e));
            grow(p->bytes+REDUCE,z.scratch_bytes);
        } else {
            lie_cuda_topk_sizes z;TRY(lie_cuda_topk_plan(1,o->columns,k,1,&p->topk_device,&z,e));
            TRY(lie_cuda_topk_scan_prepare(&z,p->stream,p->scans+i,e));
            grow(p->bytes+TOPK,z.scratch_bytes);grow(p->bytes+SCAN,z.multiblock?(p->scans[i].bytes?p->scans[i].bytes:1):0);
            grow(p->bytes+F32,(uint64_t)o->columns*4);
        }
    }
    p->bytes[VALS]=(uint64_t)maximum*4;p->bytes[COLS]=p->bytes[MAPPED]=(uint64_t)maximum*8;
    uint64_t total=0;for(uint32_t i=0;i<ROLES;++i){total=aligned(total);p->offsets[i]=total;total+=p->bytes[i];}
    p->host_ids=aligned((uint64_t)maximum*4);p->host_guard=aligned(p->host_ids+(uint64_t)maximum*8);
    lie_choose_rows_options choose={1,sizeof(choose),1,maximum,o->physical_vocabulary,SIZE_MAX};size_t metadata;TRY(lie_choose_rows_plan(&choose,&metadata,e));
    p->sizes=(lie_cuda_mapped_sample_sizes){total,p->host_guard+4,sizeof(*p)+metadata,o->columns,maximum,o->slots};
    if(p->sizes.device_bytes>o->device_budget_bytes || p->sizes.pinned_bytes>o->pinned_budget_bytes || p->sizes.metadata_bytes>o->metadata_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Mapped sampling exceeds admitted budgets");
    void *arena=NULL;lie_status r=lie_cuda_memory_allocate(memory,total,&arena,e);p->arena=(lie_cuda_span){arena,arena?total:0};TRY(r);
    void *pinned=NULL;cudaError_t ce=cudaMallocHost(&pinned,(size_t)p->sizes.pinned_bytes);p->host=(lie_cuda_span){pinned,pinned?p->sizes.pinned_bytes:0};TRY(result(ce,e));
    TRY(lie_choose_rows_create(&choose,&p->choose,e));p->phase=IDLE;return LIE_OK;
}
lie_status lie_cuda_mapped_sample_sizes_get(lie_cuda_mapped_sample *p,lie_cuda_mapped_sample_sizes *out,lie_error *e) {
    TRY(owner(p,0,e));if(!external(p,out,sizeof(*out),_Alignof(lie_cuda_mapped_sample_sizes)))return fail(e,LIE_INVALID,"Invalid mapped sampling sizes result");*out=p->sizes;return LIE_OK;
}
static lie_status arm(lie_cuda_mapped_sample *p,lie_error *e) {
    TRY(result(cudaMemcpyAsync(host(p,p->host_guard,4).data,p->guard.data,4,cudaMemcpyDeviceToHost,p->stream),e));
    return lie_cuda_completion_arm(p->completion,&p->ticket,e);
}
static lie_status read_ids(lie_cuda_mapped_sample *p,lie_error *e) {
    p->needs_drain=1;TRY(lie_cuda_index_i64_enqueue(&p->index,e));
    TRY(result(cudaMemcpyAsync(host(p,p->host_ids,(uint64_t)p->k*8).data,p->index.output.data,(size_t)p->k*8,cudaMemcpyDeviceToHost,p->stream),e));
    TRY(arm(p,e));p->phase=IDS;return LIE_OK;
}
lie_status lie_cuda_mapped_sample_begin(lie_cuda_mapped_sample *p,lie_cuda_span logits,lie_cuda_span guard,uint32_t slot,uint64_t position,lie_error *e) {
    TRY(owner(p,0,e));uint64_t bytes=(uint64_t)p->options.columns*2;
    if(p->phase!=IDLE || slot>=p->options.slots || logits.bytes<bytes || guard.bytes<4 || !external(p,logits.data,bytes,2) || !external(p,guard.data,4,4) ||
       overlaps(logits.data,bytes,guard.data,4) || overlaps(logits.data,bytes,p->options.map.data,(uint64_t)p->options.columns*8) ||
       overlaps(guard.data,4,p->options.map.data,(uint64_t)p->options.columns*8))return fail(e,LIE_INVALID,"Invalid mapped sample row or loans");
    lie_cuda_completion_state state;TRY(lie_cuda_completion_snapshot(p->completion,&state,e));if(state.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Mapped sampler completion is active");
    p->slot=slot;p->position=position;p->k=width(p,slot);p->greedy=!p->sampling[slot].present || p->sampling[slot].options.temperature<=0;
    p->logits=(lie_cuda_span){logits.data,bytes};p->guard=(lie_cuda_span){guard.data,4};
    p->index=(lie_cuda_index_args){1,sizeof(p->index),p->options.columns,p->k,p->stream,p->options.map,lane(p,COLS,(uint64_t)p->k*8),lane(p,MAPPED,(uint64_t)p->k*8),p->guard};
    lie_cuda_index_sizes ix;TRY(lie_cuda_index_i64_validate(&p->index,&ix,e));
    if(p->greedy) {
        if(p->options.columns==1) {
            p->fill=(lie_cuda_pointwise_args){.abi_version=1,.struct_bytes=sizeof(p->fill),.op=LIE_POINT_FILL_I64,.rows=1,.columns=1,.stream=p->stream,.output=p->index.indices,.guard=p->guard};
            lie_cuda_pointwise_sizes z;TRY(lie_cuda_pointwise_validate(&p->fill,&z,e));
        } else {
            lie_cuda_reduce_sizes z;TRY(lie_cuda_reduce_plan(LIE_CUDA_REDUCE_ARGMAX_BF16,1,p->options.columns,&p->reduce_device,&z,e));
            p->reduce=(lie_cuda_reduce_args){.abi_version=1,.struct_bytes=sizeof(p->reduce),.op=LIE_CUDA_REDUCE_ARGMAX_BF16,.rows=1,.columns=p->options.columns,
                .device=p->reduce_device,.stream=p->stream,.input=p->logits,.indices=p->index.indices,.scratch=lane(p,REDUCE,z.scratch_bytes),.guard=p->guard};
            TRY(lie_cuda_reduce_validate(&p->reduce,&z,e));
        }
    } else {
        p->cast=(lie_cuda_pointwise_args){.abi_version=1,.struct_bytes=sizeof(p->cast),.op=LIE_POINT_BF16_F32,.rows=1,.columns=p->options.columns,
            .stream=p->stream,.input=p->logits,.output=lane(p,F32,(uint64_t)p->options.columns*4),.guard=p->guard};
        lie_cuda_pointwise_sizes c;TRY(lie_cuda_pointwise_validate(&p->cast,&c,e));
        lie_cuda_topk_sizes z;TRY(lie_cuda_topk_plan(1,p->options.columns,p->k,1,&p->topk_device,&z,e));
        p->topk=(lie_cuda_topk_args){.abi_version=1,.struct_bytes=sizeof(p->topk),.rows=1,.columns=p->options.columns,.k=p->k,.largest=1,.device=p->topk_device,
            .stream=p->stream,.input=p->cast.output,.values=lane(p,VALS,(uint64_t)p->k*4),.indices=p->index.indices,.scratch=lane(p,TOPK,z.scratch_bytes),
            .scan=p->scans[slot],.scan_scratch=lane(p,SCAN,z.multiblock?(p->scans[slot].bytes?p->scans[slot].bytes:1):0),.guard=p->guard};
        TRY(lie_cuda_topk_validate(&p->topk,&z,e));if(z.multiblock)TRY(lie_cuda_topk_scan_check(&p->topk.scan,e));
    }
    p->phase=FAILED;p->needs_drain=1;lie_status r;
    if(p->greedy) {
        r=p->options.columns==1?lie_cuda_pointwise_enqueue(&p->fill,e):lie_cuda_reduce_enqueue(&p->reduce,e);
        if(r==LIE_OK)r=read_ids(p,e);
    } else {
        r=lie_cuda_pointwise_enqueue(&p->cast,e);if(r==LIE_OK)r=lie_cuda_topk_enqueue(&p->topk,e);
        if(r==LIE_OK)r=result(cudaMemcpyAsync(host(p,0,(uint64_t)p->k*4).data,p->topk.values.data,(size_t)p->k*4,cudaMemcpyDeviceToHost,p->stream),e);
        if(r==LIE_OK)r=arm(p,e);
        if(r==LIE_OK)p->phase=VALUES;
    }
    if(r!=LIE_OK)p->phase=FAILED;
    return r;
}
lie_status lie_cuda_mapped_sample_observe(lie_cuda_mapped_sample *p,uint32_t *ready,lie_error *e) {
    TRY(owner(p,0,e));
    if(!external(p,ready,4,4) || (p->phase!=VALUES && p->phase!=IDS && p->phase!=READY))return fail(e,LIE_INVALID,"Mapped sampling is not active");
    if(p->phase==READY){*ready=1;return LIE_OK;}
    uint32_t done;lie_status r=lie_cuda_completion_observe(p->completion,p->ticket,&done,e);if(r!=LIE_OK){p->phase=FAILED;return r;}
    if(!done){*ready=0;return LIE_OK;}
    r=lie_cuda_completion_retire(p->completion,p->ticket,e);if(r!=LIE_OK){p->phase=FAILED;return r;}
    p->ticket=(lie_cuda_completion_ticket){0};p->needs_drain=0;
    if(*(const uint32_t *)host(p,p->host_guard,4).data){p->phase=FAILED;return fail(e,LIE_BACKEND_FAILED,"Mapped sampling numerical validation failed");}
    if(p->phase==VALUES) {r=read_ids(p,e);if(r!=LIE_OK)p->phase=FAILED;*ready=0;return r;}
    const int64_t *ids=host(p,p->host_ids,(uint64_t)p->k*8).data;
    for(uint32_t i=0;i<p->k;++i)if(ids[i]<0 || (uint64_t)ids[i]>=p->options.physical_vocabulary){p->phase=FAILED;return fail(e,LIE_BACKEND_FAILED,"Mapped producer returned an invalid physical ID");}
    if(p->greedy)p->token=(int32_t)ids[0];
    else {
        lie_choose_rows_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=1,.candidates=p->k,.values=host(p,0,(uint64_t)p->k*4).data,.ids=ids,
            .value_row_stride=p->k,.id_row_stride=p->k,.positions=&p->position,.sampling=p->sampling[p->slot].options,.min_p=p->sampling[p->slot].min_p};
        r=lie_choose_rows_draw(p->choose,&a,&p->token,e);if(r!=LIE_OK){p->phase=FAILED;return r;}
    }
    p->phase=READY;*ready=1;return LIE_OK;
}
lie_status lie_cuda_mapped_sample_take(lie_cuda_mapped_sample *p,int32_t *out,lie_error *e) {
    TRY(owner(p,0,e));if(p->phase!=READY || !external(p,out,4,4) || overlaps(out,4,p->logits.data,p->logits.bytes) || overlaps(out,4,p->guard.data,4) ||
        overlaps(out,4,p->options.map.data,(uint64_t)p->options.columns*8))return fail(e,LIE_INVALID,"Mapped sample is unavailable or aliased");
    *out=p->token;p->phase=IDLE;p->logits=p->guard=(lie_cuda_span){0};return LIE_OK;
}
lie_status lie_cuda_mapped_sample_abort(lie_cuda_mapped_sample *p,lie_error *e) {
    TRY(owner(p,1,e));if(p->phase==IDLE)return LIE_OK;
    if(p->needs_drain) {
        TRY(result(cudaStreamSynchronize(p->stream),e));
        if(p->ticket.owner) {
            lie_cuda_completion_state s;TRY(lie_cuda_completion_snapshot(p->completion,&s,e));
            if(s.phase!=LIE_CUDA_COMPLETION_FAILED){uint32_t done;TRY(lie_cuda_completion_observe(p->completion,p->ticket,&done,e));
                if(!done)return fail(e,LIE_BACKEND_FAILED,"Drained mapped sample is not ready");
                TRY(lie_cuda_completion_retire(p->completion,p->ticket,e));
                }
        }
    }
    p->ticket=(lie_cuda_completion_ticket){0};p->needs_drain=0;p->phase=FAILED;return LIE_OK;
}
lie_status lie_cuda_mapped_sample_close(lie_cuda_mapped_sample **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing mapped sample close handle");
    lie_cuda_mapped_sample *p=*out;
    if(!p)return LIE_OK;
    TRY(owner(p,1,e));
    if(p->needs_drain || (p->phase!=IDLE && p->phase!=READY && p->phase!=FAILED))return fail(e,LIE_INVALID,"Mapped sampling still owns queued loans");
    if(p->arena.data){TRY(lie_cuda_memory_retire(p->memory,(lie_cache_buffer){p->arena.data,p->arena.bytes},e));p->arena=(lie_cuda_span){0};}
    if(p->host.data){TRY(result(cudaFreeHost(p->host.data),e));p->host=(lie_cuda_span){0};}
    if(p->pinned){TRY(lie_cuda_memory_unpin(p->memory,e));p->pinned=0;}lie_choose_rows_close(&p->choose);free(p);*out=NULL;return LIE_OK;
}
